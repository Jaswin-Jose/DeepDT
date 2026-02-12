import numpy as np

import torch

from scipy import sparse as sp

import os
import torch.nn.functional as f
import open3d as o3d
from time import time
from scipy.spatial import cKDTree

class ScanData:
    def __init__(self):
        self.noisy_pc = None
        self.clean_pc = None
        self.scan_name = None
        self.data_para = None

    def load_full_scan(self, file_path, cfg):
        print('file_path', file_path)
        self.noisy_pc = o3d.io.read_point_cloud(os.path.join(file_path, "noisy_points.ply"))
        self.clean_pc = o3d.io.read_point_cloud(os.path.join(file_path, "clean_points.ply"))
        print("loaded " + os.path.basename(file_path))


class DeepDT_Data(object):
    def __init__(self):
        self.label_weights = None

        # Denoising data fields
        self.noisy_points = None
        self.clean_points = None
        self.data_name = ""

        self.neigh_idx = []
        self.sub_idx = []
        self.interp_idx = []
        self.depth = []
        self.batch_feature = []


    def keys(self):
        keys = [key for key in self.__dict__.keys() if self[key] is not None]
        keys = [key for key in keys if key[:2] != '__' and key[-2:] != '__']
        return keys

    def __getitem__(self, key):
        r"""Gets the data of the attribute :obj:`key`."""
        return getattr(self, key, None)

    def __setitem__(self, key, value):
        """Sets the attribute :obj:`key` to :obj:`value`."""
        setattr(self, key, value)

    def to(self, device):
        device_data = DeepDT_Data()
        self_keys = self.keys()
        for key in self_keys:
            val = self[key]
            if isinstance(val, list):
                new_list = []
                for e in val:
                    if torch.is_tensor(e):
                        if e.dtype in (torch.int32, torch.int64):
                            new_list.append(e.to(device, dtype=torch.long))
                        else:
                            new_list.append(e.to(device))
                    else:
                        new_list.append(e)
                device_data[key] = new_list
            elif torch.is_tensor(val):
                if val.dtype in (torch.int32, torch.int64):
                    device_data[key] = val.to(device, dtype=torch.long)
                else:
                    device_data[key] = val.to(device)
            else:
                # Copy non-tensor fields (strings, scalars, etc.)
                device_data[key] = val
        return device_data


def create_full_data(scan, cfg):
    out = DeepDT_Data()
    out.data_name = scan.scan_name

    # Use noisy point cloud for feature extraction
    current_xyz = torch.from_numpy(np.asarray(scan.noisy_pc.points)).float()  
    current_normals = torch.from_numpy(np.asarray(scan.noisy_pc.normals)).float()  
    current_normals = f.normalize(current_normals, p=2, dim=1)
    
    # Store clean point cloud as target
    clean_xyz = torch.from_numpy(np.asarray(scan.clean_pc.points)).float()
    out.noisy_points = current_xyz
    out.clean_points = clean_xyz

    for i in range(cfg["num_layers"]):
        neigh_idx = get_neighbor_idx(current_xyz.numpy(), current_xyz.numpy(), cfg["k_n"])
        neigh_normals = current_normals[neigh_idx]
        neighbor_xyz = current_xyz[neigh_idx]

        depth = get_depth(current_xyz, neigh_normals, neighbor_xyz, cfg["k_n"])
        depth = depth_normalize(depth)
        if cfg["use_normal"]:
            relative_normal = get_normal(current_normals, neigh_normals)
            batch_feature = torch.cat((depth.unsqueeze(2), relative_normal), dim=2)
        else:
            batch_feature = depth.unsqueeze(2)

        if not cfg["is_training"]:
            torch.manual_seed(0)

        N = current_xyz.shape[0]
        sub_size = max(1, N // cfg['sub_sampling_ratio'][i])
        sub_idx = torch.randperm(N)[:sub_size]

        sub_points = current_xyz[sub_idx]
        sub_normals = current_normals[sub_idx]

        pool_i = neigh_idx[sub_idx]
        up_i = get_neighbor_idx(sub_points.numpy(), current_xyz.numpy(), 1)

        out.neigh_idx.append(neigh_idx)
        out.sub_idx.append(pool_i)
        out.interp_idx.append(up_i)
        out.batch_feature.append(batch_feature)
        current_xyz = sub_points
        current_normals = sub_normals

    return out


def get_neighbor_idx(pc, query_pts, k):
    kdtree = cKDTree(pc)
    # Clamp k to available points to avoid IndexError at deep layers
    k_actual = min(k, len(pc))
    (x, idx) = kdtree.query(query_pts, k_actual, workers=-1)
    # If k_actual < k, pad with last valid index
    if k_actual < k:
        pad_idx = np.tile(idx[:, -1:], (1, k - k_actual))
        idx = np.concatenate([idx, pad_idx], axis=1)
    idxs = torch.from_numpy(idx)
    return idxs       


def get_depth(point_xyz, neighbor_normals, neighbor_xyz, k):

    
                                                                 
    relative_xyz = point_xyz.unsqueeze(1) - neighbor_xyz       

    depth = torch.mul(neighbor_normals, relative_xyz)

    depth = torch.sum(depth, 2)                           

    return depth


def get_normal(point_normals, neighbor_normals):
    depth = torch.sum(torch.mul(neighbor_normals, point_normals.unsqueeze(1)), 2, keepdim=True) 
    normals1 = torch.mul(depth, neighbor_normals) 
    normals2 = point_normals.unsqueeze(1) - normals1
    relative_normals = torch.cat((normals1, normals2), dim=2)

    return relative_normals


def depth_normalize(depth):

    max_depth = torch.clamp(torch.max(torch.abs(depth), 1, keepdim=True)[0], min=1e-12)
    depth = depth / max_depth

    return depth


def normalize(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)