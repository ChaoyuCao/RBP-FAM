import os
import numpy as np
import torch
import torch.nn.functional as F
from Bio.PDB import MMCIFParser, PDBParser
from data.chemistry import AtomRadii, AtomMass
from data.chemistry import ResidueDictionary, RNALetters, DNALetters
from data.chemistry import RosettaParams
from data.chemistry import def_atom_features, rosetta_atom_type_map
import json


atom_fea_dict = def_atom_features()


def _read_af3_plddt(model_path, expected_length, chain_ids=None):
    parser = MMCIFParser(QUIET=True)
    model = parser.get_structure('af3', model_path)[0]
    chains = [model[chain_id] for chain_id in chain_ids] if chain_ids else list(model.get_chains())
    scores = []
    for chain in chains:
        for residue in chain.get_residues():
            atoms = list(residue.get_atoms())
            if not atoms:
                continue
            representative = None
            for atom_name in ('CA', "C4'", 'P'):
                if atom_name in residue:
                    representative = residue[atom_name]
                    break
            atom = representative if representative is not None else atoms[0]
            scores.append(atom.get_bfactor())
            if len(scores) == expected_length:
                return torch.tensor(scores, dtype=torch.float32) / 100.0
    raise ValueError(
        f'AF3 model contains {len(scores)} usable tokens, expected {expected_length}: {model_path}'
    )
        
        
def load_af3_graph_features(
    af3_dir,
    pdb_id,
    graph_length,
    edge_index,
    token_indices=None,
    chain_ids=None,
    cache_path=None,
):
    """Load AF3 confidence/pair features aligned to graph nodes and edges."""
    if cache_path and os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location='cpu', weights_only=True)
        if (
            torch.equal(cached['edge_index'], edge_index.cpu())
            and cached['graph_length'] == graph_length
        ):
            return (
                cached['plddt'],
                cached['edge_pae'],
                cached['edge_contact'],
                cached['edge_pair'],
            )

    prediction_dir = os.path.join(
        af3_dir, pdb_id.lower(), 'predicted', pdb_id.lower()
    )
    confidence_path = os.path.join(
        prediction_dir, f'{pdb_id.lower()}_confidences.json'
    )
    embedding_path = os.path.join(
        prediction_dir, 'seed-1_embeddings', 'embeddings.npz'
    )
    model_path = os.path.join(prediction_dir, f'{pdb_id.lower()}_model.cif')

    with open(confidence_path, encoding='utf-8') as handle:
        confidence = json.load(handle)
    pae = np.asarray(confidence['pae'], dtype=np.float32)
    contact = np.asarray(confidence['contact_probs'], dtype=np.float32)
    pair = np.load(embedding_path)['pair_embeddings']

    if token_indices is None:
        token_indices = torch.arange(graph_length, dtype=torch.long)
    token_indices = torch.as_tensor(token_indices, dtype=torch.long).cpu()
    if token_indices.numel() != graph_length:
        raise ValueError('token_indices must contain one AF3 token index per graph node')

    src = token_indices[edge_index[0].cpu()].numpy()
    dst = token_indices[edge_index[1].cpu()].numpy()
    max_index = int(token_indices.max()) if token_indices.numel() else -1
    if max_index >= pae.shape[0] or max_index >= pair.shape[0]:
        raise ValueError(
            f'Graph token index {max_index} exceeds AF3 output length '
            f'{min(pae.shape[0], pair.shape[0])} for {pdb_id}'
        )

    full_length = max_index + 1
    full_plddt = _read_af3_plddt(model_path, full_length, chain_ids=chain_ids)
    plddt = full_plddt[token_indices]
    edge_pae = torch.from_numpy(pae[src, dst])
    edge_contact = torch.from_numpy(contact[src, dst])
    edge_pair = torch.from_numpy(np.asarray(pair[src, dst], dtype=np.float32))
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(
            {
                'graph_length': graph_length,
                'edge_index': edge_index.cpu(),
                'plddt': plddt,
                'edge_pae': edge_pae,
                'edge_contact': edge_contact,
                'edge_pair': edge_pair,
            },
            cache_path,
        )
    return plddt, edge_pae, edge_contact, edge_pair


def check_protein_residue(residue):
    resname = residue.get_resname()
    if resname in ResidueDictionary.keys():
        return True
    else:
        return False


def check_protein_atom(atom):
    resname = atom.get_parent().get_resname()
    rosetta_valid = atom.get_name() in rosetta_atom_type_map[ResidueDictionary[resname]].keys()
    atom_valid = atom.get_name()[0] in AtomRadii.keys()
    return atom_valid and rosetta_valid


def residue_features(residue):
    resname = residue.get_resname()
    atom_features = []
    rosetta_params = []
    coords_dict = {'N': None, 'CA': None, 'C': None, 'O': None, 'R': []}
    for i, atom in enumerate(residue.get_atoms()):
        if not check_protein_atom(atom):
            continue
        atom_name = atom.get_name()
        atom_type = atom_name[0]
                
        #* chemical feature
        mass = AtomMass[atom_type]
        radius = AtomRadii[atom_type]
        bfactor = atom.get_bfactor()
        is_sidechain = 0 if atom_name in ['N','CA','C','O'] else 1
        try:
            #! charge, num_H, ring
            atom_chem_fea = atom_fea_dict[ResidueDictionary[resname]][atom_name]
        except KeyError:
            atom_chem_fea = [0.5, 0.5, 0.5]
        atom_feature = [mass / 32.0, 
                        radius / 1.8,
                        bfactor, is_sidechain] + atom_chem_fea
        atom_features.append(atom_feature)
        
        #* rosetta
        rosetta_type = rosetta_atom_type_map[ResidueDictionary[resname]][atom_name]
        rosetta_param = list(RosettaParams[rosetta_type].values())
        rosetta_params.append(rosetta_param)  #* list
        
        #* coords
        if not is_sidechain:
            coords_dict[atom_name] = atom.get_coord()
        else:
            coords_dict['R'].append(atom.get_coord())

    #* check missing value for N, CA, C and O
    for key, value in coords_dict.items():
        if key == 'R':
            continue
        if value is None:
            coords_dict[key] = [0.0, 0.0, 0.0]
    if len(coords_dict['R']) == 0:
        coords_dict['R'] = [coords_dict['CA']]

    #* get mean feature values as residue's atom features
    atom_features = np.array(atom_features)
    bfactors = atom_features[:, 2]
    max_bfactor, min_bfactor = np.max(bfactors), np.min(bfactors)
    if (max_bfactor - min_bfactor) == 0:
        res_bfactor = np.zeros(bfactors.shape) + 0.5
    else:
        res_bfactor = (bfactors - min_bfactor) / (max_bfactor - min_bfactor)
    atom_features = np.mean(np.array(atom_features), axis=0)
    atom_features[2] = np.mean(res_bfactor)
    
    #* mean rosetta_params
    rosetta_params = np.mean(rosetta_params, axis=0)

    #* merge coords to ndarray
    coords = [coords_dict['N'], coords_dict['CA'], coords_dict['C'], coords_dict['O'], np.mean(np.array(coords_dict['R']), axis=0)]
    coords = np.array(coords)  # (5, 3)
    return atom_features, rosetta_params, coords

        
def read_cif(file_path):
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure('struct', file_path)
    model = structure[0]
    chain = next(model.get_chains())
    residues = list(chain.get_residues())
    
    coords = []
    atom_features = []
    rosetta_params = []
    for residue in residues:       
        if not check_protein_residue(residue):
            continue
        atom_avg_fea, avg_rosetta_params, res_coords = residue_features(residue)
        atom_features.append(atom_avg_fea)
        rosetta_params.append(avg_rosetta_params)
        coords.append(res_coords)
    atom_features = np.array(atom_features)
    rosetta_params = np.array(rosetta_params)
    coords = np.array(coords)
    return atom_features, rosetta_params, coords


def residue_coords(residue, mol_type):
    resname = residue.get_resname()
    if mol_type == 'prot':
        coords_dict = {'N': None, 'CA': None, 'C': None, 'O': None, 'R': []}
        for i, atom in enumerate(residue.get_atoms()):
            if not resname == 'UNK':
                if not check_protein_atom(atom):
                    continue
            atom_name = atom.get_name()
            atom_type = atom_name[0]
            is_sidechain = 0 if atom_name in ['N','CA','C','O'] else 1
            #* coords
            if not is_sidechain:
                coords_dict[atom_name] = atom.get_coord()
            else:
                coords_dict['R'].append(atom.get_coord())
        for key, value in coords_dict.items():
            if key == 'R':
                continue
            if value is None:
                coords_dict[key] = [0.0, 0.0, 0.0]
        if len(coords_dict['R']) == 0:
            coords_dict['R'] = [coords_dict['CA']]
        coords = [coords_dict['N'], coords_dict['CA'], coords_dict['C'], coords_dict['O'], np.mean(np.array(coords_dict['R']), axis=0)]
        
    else:
        # [C4', P, N1/N9, O5', C5']
        coords_dict = { "C4'": None, "P": None, 'N': None, "O5'": None, "C5'": None}
        for i, atom in enumerate(residue.get_atoms()):
            atom_name = atom.get_name().strip()
            if atom_name not in ["P", "C4'", "N1", "N9", "O5'", "C5'"]:
                continue
            if atom_name == 'N1' or atom_name == 'N9':
                atom_name = "N"
            coords_dict[atom_name] = atom.get_coord()

        for key, value in coords_dict.items():
            if value is None:
                coords_dict[key] = [0.0, 0.0, 0.0]
        coords = [coords_dict["C4'"], coords_dict["P"], coords_dict["N"], coords_dict["O5'"], coords_dict["C5'"]]
    return np.array(coords)


def is_hetero(residue):
    hetfield = residue.get_id()[0]
    return hetfield != ' '

def read_coords(file_path, prot_chain_ids, rna_chain_ids):
    if file_path.endswith('.cif'):
        parser = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)
    structure = parser.get_structure('struct', file_path)
    model = structure[0]
    coords = []
    for chain_id in prot_chain_ids:
        chain = model[chain_id]
        for residue in list(chain.get_residues()):
            #resname = residue.get_resname().strip()
            #if resname not in ResidueDictionary or is_hetero(residue):
            #    continue
            res_coords = residue_coords(residue, 'prot')
            coords.append(res_coords)
    rnas = []
    for chain_id in rna_chain_ids:
        chain = model[chain_id]            
        for residue in list(chain.get_residues()):
            #resname = residue.get_resname().strip()
            #if resname not in RNALetters + DNALetters or is_hetero(residue):
            #    continue
            res_coords = residue_coords(residue, 'rna')
            coords.append(res_coords)

    return np.array(coords)


def read_pdb(file_path, chain_id):
    #print(file_path)
    if file_path.endswith('.pdb'):
        parser = PDBParser(QUIET=True)
    else:
        parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure('struct', file_path)
    model = structure[0]
    chain = model[chain_id]
    residues = list(chain.get_residues())
    #print([ResidueDictionary[residue.get_resname()] for residue in residues if residue.get_resname() in ResidueDictionary.keys()])
    coords = []
    atom_features = []
    rosetta_params = []
    for residue in residues:     
        if not check_protein_residue(residue):
            continue
        atom_avg_fea, avg_rosetta_params, res_coords = residue_features(residue)
        atom_features.append(atom_avg_fea)
        rosetta_params.append(avg_rosetta_params)
        coords.append(res_coords)
    atom_features = np.array(atom_features)
    rosetta_params = np.array(rosetta_params)
    coords = np.array(coords)
    return atom_features, rosetta_params, coords


def get_dssp(pdb_id, dataset_name, main_dir='MMINN_set'):
    main_dir = os.path.join(main_dir, dataset_name)
    filepath = os.path.join(main_dir, f'{pdb_id}.txt')
    with open(filepath, 'r') as file:
        lines = file.readlines()
    dssp_array = []
    for line in lines[1:]:
        parts = line.split(' ') 
        dssp = parts[17:31]
        dssp_array.append([float(d) for d in dssp])
    dssp_array = np.array(dssp_array)
    return dssp_array


def get_pssm(pdb_id, dataset_name, main_dir='MMINN_set'):
    main_dir = os.path.join(main_dir, dataset_name)
    filepath = os.path.join(main_dir, f'{pdb_id}.txt')
    with open(filepath, 'r') as file:
        lines = file.readlines()
    pssm_array = []
    for line in lines[1:]:
        parts = line.split(' ') 
        pssm = parts[34:54]
        pssm_array.append([float(p) for p in pssm])
    pssm_array = np.array(pssm_array)
    return pssm_array


def get_hhm(pdb_id, dataset_name, main_dir='MMINN_set'):
    main_dir = os.path.join(main_dir, dataset_name)
    filepath = os.path.join(main_dir, f'{pdb_id}.txt')
    with open(filepath, 'r') as file:
        lines = file.readlines()
    hhm_array = []
    for line in lines[1:]:
        parts = line.split(' ') 
        hhm = parts[54:84]
        hhm_array.append([float(h) for h in hhm])
    hhm_array = np.array(hhm_array)
    return hhm_array


def lst_to_tensor(lst, dtype_=torch.float32):
    tensors = []
    for array in lst:
        if not isinstance(array, torch.Tensor):
            tensor = torch.tensor(array, dtype=dtype_)
        else:
            tensor = array
        tensors.append(tensor)
    return tensors


def positional_embeddings(edge_index, num_embeddings=16):
    d = edge_index[0] - edge_index[1]

    frequency = torch.exp(
        torch.arange(0, num_embeddings, 2, dtype=torch.float32, device=edge_index.device)
        * -(np.log(10000.0) / num_embeddings)
    )
    angles = d.unsqueeze(-1) * frequency
    PE = torch.cat((torch.cos(angles), torch.sin(angles)), -1)
    return PE


def get_angle(X, eps=1e-7):
    # psi, omega, phi
    X = torch.reshape(X[:, :3], [3*X.shape[0], 3])
    dX = X[1:] - X[:-1]
    U = F.normalize(dX, dim=-1)
    u_2 = U[:-2]
    u_1 = U[1:-1]
    u_0 = U[2:]

    # Backbone normals
    n_2 = F.normalize(torch.cross(u_2, u_1), dim=-1)
    n_1 = F.normalize(torch.cross(u_1, u_0), dim=-1)

    # Angle between normals
    cosD = torch.sum(n_2 * n_1, -1)
    cosD = torch.clamp(cosD, -1 + eps, 1 - eps)
    D = torch.sign(torch.sum(u_2 * n_1, -1)) * torch.acos(cosD)
    D = F.pad(D, [1, 2]) # This scheme will remove phi[0], psi[-1], omega[-1]
    D = torch.reshape(D, [-1, 3])
    dihedral = torch.cat([torch.cos(D), torch.sin(D)], 1)

    # alpha, beta, gamma
    cosD = (u_2 * u_1).sum(-1) # alpha_{i}, gamma_{i}, beta_{i+1}
    cosD = torch.clamp(cosD, -1 + eps, 1 - eps)
    D = torch.acos(cosD)
    D = F.pad(D, [1, 2])
    D = torch.reshape(D, [-1, 3])
    bond_angles = torch.cat((torch.cos(D), torch.sin(D)), 1)

    node_angles = torch.cat((dihedral, bond_angles), 1)
    return node_angles # dim = 12


def _rbf(D, D_min=0., D_max=20., D_count=16):
    '''
    Returns an RBF embedding of `torch.Tensor` `D` along a new axis=-1.
    That is, if `D` has shape [...dims], then the returned tensor will have shape [...dims, D_count].
    '''
    D_mu = torch.linspace(D_min, D_max, D_count, device=D.device)
    D_mu = D_mu.view([1, -1])
    D_sigma = (D_max - D_min) / D_count
    D_expand = torch.unsqueeze(D, -1)

    RBF = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)
    return RBF


def get_distance(X, edge_index):
    atom_N = X[:,0]  # [L, 3]
    atom_Ca = X[:,1]
    atom_C = X[:,2]
    atom_O = X[:,3]
    atom_R = X[:,4]
    node_list = ['Ca-N', 'Ca-C', 'Ca-O', 'N-C', 'N-O', 'O-C', 'R-N', 'R-Ca', "R-C", 'R-O']
    node_dist = []
    for pair in node_list:
        atom1, atom2 = pair.split('-')
        E_vectors = vars()['atom_' + atom1] - vars()['atom_' + atom2]
        rbf = _rbf(E_vectors.norm(dim=-1))
        node_dist.append(rbf)
    node_dist = torch.cat(node_dist, dim=-1) # dim = [N, 10 * 16]

    atom_list = ["N", "Ca", "C", "O", "R"]
    edge_dist = []
    for atom1 in atom_list:
        for atom2 in atom_list:
            E_vectors = vars()['atom_' + atom1][edge_index[0]] - vars()['atom_' + atom2][edge_index[1]]
            rbf = _rbf(E_vectors.norm(dim=-1))
            edge_dist.append(rbf)
    edge_dist = torch.cat(edge_dist, dim=-1) # dim = [E, 25 * 16]

    return node_dist, edge_dist


def get_direction_orientation(X, edge_index): # N, CA, C, O, R
    X_N = X[:,0]  # [L, 3]
    X_Ca = X[:,1]
    X_C = X[:,2]
    u = F.normalize(X_Ca - X_N, dim=-1)
    v = F.normalize(X_C - X_Ca, dim=-1)
    b = F.normalize(u - v, dim=-1)
    n = F.normalize(torch.linalg.cross(u, v), dim=-1)
    local_frame = torch.stack([b, n, torch.cross(b, n)], dim=-1) # [L, 3, 3] (3 column vectors)

    node_j, node_i = edge_index

    t = F.normalize(X[:, [0,2,3,4]] - X_Ca.unsqueeze(1), dim=-1) # [L, 4, 3]
    node_direction = torch.matmul(t, local_frame).reshape(t.shape[0], -1) # [L, 4 * 3]

    t = F.normalize(X[node_j] - X_Ca[node_i].unsqueeze(1), dim=-1) # [E, 5, 3]
    edge_direction_ji = torch.matmul(t, local_frame[node_i]).reshape(t.shape[0], -1) # [E, 5 * 3]
    t = F.normalize(X[node_i] - X_Ca[node_j].unsqueeze(1), dim=-1) # [E, 5, 3]
    edge_direction_ij = torch.matmul(t, local_frame[node_j]).reshape(t.shape[0], -1) # [E, 5 * 3] # slightly improve performance
    edge_direction = torch.cat([edge_direction_ji, edge_direction_ij], dim = -1) # [E, 2 * 5 * 3]

    r = torch.matmul(local_frame[node_i].transpose(-1,-2), local_frame[node_j]) # [E, 3, 3]
    edge_orientation = _quaternions(r) # [E, 4]

    return node_direction, edge_direction, edge_orientation


def _quaternions(R):
    """ Convert a batch of 3D rotations [R] to quaternions [Q]
        R [E,3,3]
        Q [E,4]
    """
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    Rxx, Ryy, Rzz = diag.unbind(-1)
    magnitudes = 0.5 * torch.sqrt(torch.abs(1 + torch.stack([
          Rxx - Ryy - Rzz,
        - Rxx + Ryy - Rzz,
        - Rxx - Ryy + Rzz
    ], -1)))
    _R = lambda i,j: R[:,i,j]
    signs = torch.sign(torch.stack([
        _R(2,1) - _R(1,2),
        _R(0,2) - _R(2,0),
        _R(1,0) - _R(0,1)
    ], -1))
    xyz = signs * magnitudes
    # The relu enforces a non-negative trace
    w = torch.sqrt(F.relu(1 + diag.sum(-1, keepdim=True))) / 2.
    Q = torch.cat((xyz, w), -1)
    Q = F.normalize(Q, dim=-1)

    return Q


def get_geo_feat(X, edge_index):
    pos_embeddings = positional_embeddings(edge_index)
    node_angles = get_angle(X)
    node_dist, edge_dist = get_distance(X, edge_index)
    node_direction, edge_direction, edge_orientation = get_direction_orientation(X, edge_index)

    geo_node_feat = torch.cat([node_angles, node_dist, node_direction], dim=-1)
    geo_edge_feat = torch.cat([pos_embeddings, edge_orientation, edge_dist, edge_direction], dim=-1)

    return geo_node_feat, geo_edge_feat



