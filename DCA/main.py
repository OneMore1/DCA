from __future__ import print_function, division
import argparse
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["GOTO_NUM_THREADS"] = "16"

os.environ["NUMEXPR_NUM_THREADS"] = "16"

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import itertools

import argparse
from utils import large_constrcut,build_spatial_graph_and_weights,sparse_spectral_clustering,match_labels,validate
from model import DCA,MySwinUNETR
import time
import nibabel as nib
import torch.nn as nn
import warnings 
import argparse
from torch.nn.parameter import Parameter

warnings.filterwarnings("ignore")


def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', 't', 'yes', 'y', '1'):
        return True
    if value.lower() in ('false', 'f', 'no', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


def train_DCA(swin,origin,background_mask,evaluation_data,data_dir):

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    model = DCA(
        swin,
        n_z=args.n_z,
        n_clusters=args.n_clusters,
        background_mask=background_mask,
        ).to(device)
    start = time.time()        

    for name, param in model.swinunetr.named_parameters():
        if 'c3d' in name or 'out' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    optimizer = optim.Adam([
        {'params': [
            p for n, p in model.swinunetr.named_parameters() 
            if p.requires_grad
        ],
        'lr': args.lr},
        {'params': [model.D], 'lr': args.lr},   # cluster centroids
    ])

    data = torch.from_numpy(origin).float()
    data = data.unsqueeze(0).to(device)

    # The voxel graph is built on the CPU and moved to the device once.
    D, H, W = background_mask.shape
    mask = torch.as_tensor(background_mask)
    valid_idx = torch.nonzero(mask == 0)                # [N, 3]
    index_map = -torch.ones(D, H, W, dtype=torch.long)
    index_map[mask == 0] = torch.arange(valid_idx.shape[0])
    # 6-neighbour
    # offsets = torch.tensor([
    #     [0, 0, 1], [0, 0, -1],
    #     [0, 1, 0], [0, -1, 0],
    #     [1, 0, 0], [-1, 0, 0],
    # ])

    # 26-neighbour
    offsets = torch.tensor(
        [
            [dx, dy, dz]
            for dx, dy, dz in itertools.product((-1, 0, 1), repeat=3)
            if not (dx == dy == dz == 0)           # exclude the centre voxel
        ],
        dtype=torch.long,
    )

    upper = torch.tensor([D, H, W])
    neighbors = valid_idx[:, None, :] + offsets[None, :, :]            # [N, 26, 3]
    inside = ((neighbors >= 0) & (neighbors < upper)).all(dim=-1)      # [N, 26]
    clipped = torch.minimum(neighbors.clamp(min=0), upper - 1)
    target = index_map[clipped[..., 0], clipped[..., 1], clipped[..., 2]]
    keep = inside & (target >= 0)
    source = torch.arange(valid_idx.shape[0])[:, None].expand_as(target)

    edge_index = torch.stack([source[keep], target[keep]]).contiguous().to(device)  # [2, E]


    model.train()
    print('start tunning')
    best_h = -np.inf
    best_labels = None
    for epoch in range(args.epoch):
        optimizer.zero_grad()
        x_bar, tmp_s, z,hidden = model(data,epoch)

        ## valid flatten
        mask_flat = background_mask.flatten()  
        valid_mask = mask_flat == 0             
        valid_mask = torch.tensor(valid_mask).to(device)
        
        hidden_permuted = hidden.permute(0, 2, 3, 4, 1) 
        if not hidden_permuted.is_contiguous():
            hidden_permuted = hidden_permuted.contiguous()
        hidden_flat = hidden_permuted.view(-1, hidden.shape[1])  
        recon_permuted = x_bar.permute(0, 2, 3, 4, 1)
        if not recon_permuted.is_contiguous():
            recon_permuted = recon_permuted.contiguous()
        recon_flat = recon_permuted.view(-1, x_bar.shape[1])

        valid_indices = torch.nonzero(valid_mask, as_tuple=True)[0] 
        valid_voxels = torch.index_select(hidden_flat, dim=0, index=valid_indices)
        valid_recon = torch.index_select(recon_flat, dim=0, index=valid_indices)

        edge_weight = build_spatial_graph_and_weights(
            edge_index,  # [96, 96, 96]
            valid_voxels
        )

        labels = sparse_spectral_clustering(edge_index.detach().cpu(), edge_weight.detach().cpu(), (torch.max(edge_index)+1).item(), args.n_clusters, seed=args.seed)

        if epoch > 0:
            labels = match_labels(prev_labels, labels, args.n_clusters)
        prev_labels = labels.copy()

        kl_loss = model.total_loss(data, x_bar, tmp_s, target=torch.tensor(labels).long().to(device))
        
        loss = kl_loss
        print('epoch:',epoch)
        # print('reconstr_loss',recon)
        print('kl_loss',kl_loss) 
        
        loss.backward()
        optimizer.step()
        label_3d = np.full(background_mask.shape, -1)  # Initialize with -1 to mark background areas
        # y_pred = target_distribution(tmp_s).argmax(1).cpu()
        label_3d[background_mask == 0] = labels 
        if args.vali :
            homogeneity = validate(data_dir, label_3d+1) #input numpy
            score = -np.inf if np.isnan(homogeneity) else homogeneity
            if best_labels is None or score > best_h:
                best_h = score
                best_labels = label_3d
            label_3d = best_labels

    # edge_weight = build_spatial_graph_and_weights(
    #     edge_index, 
    #     valid_voxels
    # )
    # labels = weighted_bfs_connected_clustering(edge_index.detach(), edge_weight.detach(), (torch.max(edge_index)+1).item(), args.n_clusters)

    end = time.time() 
    print('Running time: ', end-start)
    return label_3d
    

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='DCA training',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--n_clusters','-k', default=100, type=int) #38
    parser.add_argument('--n_z', default=256, type=int)
    parser.add_argument('--epoch','-e', default=8, type=int)
    parser.add_argument('--dis_mask',default=None,
                        help='tissue mask shared by all subjects; by default data/mask/<subject>_tissue_mask.nii.gz is used')
    parser.add_argument('--vali','-v',type=str2bool,nargs='?',const=True,default=True) # For small Memory, choose False and set smaller epoch about 8 to avoid overfit.
    parser.add_argument('--seed',type=int,default=None,
                        help='random seed for the centroids and the spectral clustering; unset = a different atlas on every run')
    parser.add_argument('--checkpoint',default='data/swin_model_epoch_30.pth')
    parser.add_argument('--out_dir',default='results/output')


    args = parser.parse_args()
    print(args)
    args.cuda = torch.cuda.is_available()
    print("use cuda: {}".format(args.cuda))
    print("gpu counts:", torch.cuda.device_count())
    torch.cuda.empty_cache()
    device = torch.device("cuda" if args.cuda else "cpu")

    subj_list_file = r'data/sub_test.txt'

    with open(subj_list_file, 'r') as f:
        subj_ids = [s.strip() for s in f.read().splitlines() if s.strip()]

    checkpoint_path = args.checkpoint
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Pretrained checkpoint not found: {checkpoint_path}. "
            "Download swin_model_epoch_30.pth (see README) and place it in DCA/data/, "
            "or pass its location with --checkpoint.")

    os.makedirs(args.out_dir, exist_ok=True)

    # import random
    # subj_ids_copy = subj_ids[:]  #shuffle
    # random.shuffle(subj_ids_copy)

    # Loop over each subject ID in the list
    for idx, subj_id in enumerate(subj_ids):
        k_cluster = args.n_clusters
        args.n_clusters = k_cluster
        print(f"\n[ {idx+1}/{len(subj_ids)} ]  Processing subject {subj_id} …")

        result_file = os.path.join(args.out_dir, f'hcp_{subj_id}_{k_cluster}.npy')
        if os.path.isfile(result_file):
            print(f"  ->  {result_file} already exists, skip.")
            continue

        data_dir = fr'data/fmri/{subj_id}_FWHM3.nii.gz'
        dis_mask_dir = args.dis_mask if args.dis_mask else fr'data/mask/{subj_id}_tissue_mask.nii.gz'

        dis_mask = nib.load(dis_mask_dir).get_fdata()
        dis_mask = (dis_mask==1) | (dis_mask==11)
        # 1: left grey matter
        # 2: left white matter
        # 3: left subcortex
        # 11: right grey matter
        # 12: right white matter
        # 13: right subcortex
        # 20: corpus callosum
        dis_mask = large_constrcut(dis_mask)  #processing isolate points

        original_volume = nib.load(data_dir).get_fdata().astype('float32')
        original_volume = np.transpose(original_volume, (3, 0, 1, 2))
        evaluation_data = original_volume

        background_mask = (dis_mask == 0)
        background_mask = np.broadcast_to(background_mask, original_volume.shape)
        nb_vals = original_volume[~background_mask]
        if nb_vals.min() != nb_vals.max():
            mean, std = nb_vals.mean(), nb_vals.std()
            original_volume[~background_mask] = (nb_vals - mean) / std
        original_volume[background_mask] = 0
        normalized_original = original_volume

        model = MySwinUNETR(img_size=(96,96,96), in_channels=300,
                            out_channels=300, feature_size=48,
                            emb_size=256, use_checkpoint=False).to(device)
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"  -> checkpoint loaded ({checkpoint_path})")

        label_3d = train_DCA(model,normalized_original,background_mask[0],evaluation_data,data_dir)


        np.save(result_file, label_3d+1)
        print(f"  -> saved {result_file}")
