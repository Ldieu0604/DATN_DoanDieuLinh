import numpy as np
import os
import argparse
import random
import torch
import torch.nn as nn
from pathlib import Path

from models.gat import GATNet
from models.gat_gcn import GAT_GCN
from models.gcn import GCNNet
from models.ginconv import GINConvNet

from utils_drp import *
from utils_drp import combine_mol_frag_collate
from torch.utils.data import DataLoader 

DIR = Path(__file__).parent
DATA_DIR = DIR / 'data'
RESULT_DIR = DIR / 'result'
RESULT_DIR.mkdir(parents=True, exist_ok=True)

def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# training function at each epoch
def train(model, device, train_loader, optimizer, epoch, log_interval):
    print('Training on {} samples...'.format(len(train_loader.dataset)))
    model.train()
    loss_fn = nn.MSELoss()
    avg_loss = []
    for batch_idx, data in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()
        output, _ = model(data)
        loss = loss_fn(output, data.y.view(-1, 1).float().to(device))
        loss.backward()
        optimizer.step()
        avg_loss.append(loss.item())
        if batch_idx % log_interval == 0:
            print('Train epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(epoch,
                                                                           batch_idx * train_loader.batch_size,
                                                                           len(train_loader.dataset),
                                                                           100. * batch_idx / len(train_loader),
                                                                           loss.item()))
    return sum(avg_loss)/len(avg_loss)

def predicting(model, device, loader):
    model.eval()
    total_preds = torch.Tensor()
    total_labels = torch.Tensor()
    print('Make prediction for {} samples...'.format(len(loader.dataset)))
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            output, _ = model(data)
            total_preds = torch.cat((total_preds, output.cpu()), 0)
            total_labels = torch.cat((total_labels, data.y.view(-1, 1).cpu()), 0)
    return total_labels.numpy().flatten(), total_preds.numpy().flatten()

def main(modeling, train_batch, val_batch, test_batch, lr, num_epoch, log_interval, cuda_name, fold, seed=42, model_kwargs=None, run_tag=''):
    set_seed(seed)
    print('Seed: ', seed)
    print('Fold: ', fold)
    print('Learning rate: ', lr)
    print('Epochs: ', num_epoch)

    model_st = modeling.__name__ + run_tag
    dataset = 'GDSC'
    train_losses = []
    val_losses = []
    val_pearsons = []
    print('\nrunning on ', model_st + '_' + dataset )
    fold_data_dir = DATA_DIR / f'fold_{fold}'
    processed_data_file_train = fold_data_dir / 'processed' / f'{dataset}_train_mix.pt'
    processed_data_file_val = fold_data_dir / 'processed' / f'{dataset}_val_mix.pt'
    processed_data_file_test = fold_data_dir / 'processed' / f'{dataset}_test_mix.pt'
    
    if ((not os.path.isfile(processed_data_file_train)) or (not os.path.isfile(processed_data_file_val)) or (not os.path.isfile(processed_data_file_test))):
        print('please run preprocess.py to prepare data in pytorch format!')
        
    else:
        # Load dữ liệu nhanh qua TestbedDataset 
        train_data = TestbedDataset(root=str(fold_data_dir), dataset=dataset+'_train_mix')
        val_data = TestbedDataset(root=str(fold_data_dir), dataset=dataset+'_val_mix')
        test_data = TestbedDataset(root=str(fold_data_dir), dataset=dataset+'_test_mix')

        # Sử dụng DataLoader chuẩn của PyTorch
        train_loader = DataLoader(train_data, batch_size=train_batch, shuffle=True, collate_fn=combine_mol_frag_collate)
        val_loader = DataLoader(val_data, batch_size=val_batch, shuffle=False, collate_fn=combine_mol_frag_collate)
        test_loader = DataLoader(test_data, batch_size=test_batch, shuffle=False, collate_fn=combine_mol_frag_collate)
        
        print("CPU/GPU: ", torch.cuda.is_available())
                
        # training the model
        device = torch.device(cuda_name if torch.cuda.is_available() else "cpu")
        print("Device in use:", device)
        model = modeling(**(model_kwargs or {})).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        best_mse = 1000
        best_pearson = -1 
        best_epoch = -1

        fold_result_dir = RESULT_DIR / f'fold_{fold}'
        fold_result_dir.mkdir(parents=True, exist_ok=True)

        model_file_name = fold_result_dir / ('model_' + model_st + '_' + dataset + '_seed' + str(seed) + '.model')
        result_file_name = fold_result_dir / ('result_' + model_st + '_' + dataset + '_seed' + str(seed) + '.csv')
        best_test = None
        loss_fig_name = fold_result_dir / ('model_' + model_st + '_' + dataset + '_loss')
        pearson_fig_name = fold_result_dir / ('model_' + model_st + '_' + dataset + '_pearson')
        
        for epoch in range(num_epoch):
            train_loss = train(model, device, train_loader, optimizer, epoch+1, log_interval)
            G, P = predicting(model, device, val_loader)
            ret = [rmse(G, P), mse(G, P), pearson(G, P), spearman(G, P)]
                        
            G_test, P_test = predicting(model, device, test_loader)
            ret_test = [rmse(G_test, P_test), mse(G_test, P_test), pearson(G_test, P_test), spearman(G_test, P_test)]

            train_losses.append(train_loss)
            val_losses.append(ret[1])
            val_pearsons.append(ret[2])

            if ret[1] < best_mse:
                torch.save(model.state_dict(), model_file_name)
                with open(result_file_name, 'w') as f:
                    f.write('rmse,mse,pearson,spearman\n')
                    f.write(','.join(map(str, ret_test)))
                best_epoch = epoch+1
                best_mse = ret[1]
                best_pearson = ret[2]
                best_test = ret_test
                print(' rmse improved at epoch ', best_epoch, '; best_mse:', best_mse, model_st, dataset)
                print('   [VAL]  pearson: {:.4f} | [TEST] rmse: {:.4f} mse: {:.6f} pearson: {:.4f} spearman: {:.4f}'.format(ret[2], *ret_test))
            else:
                print(' no improvement since epoch ', best_epoch, '; best_mse, best pearson:', best_mse, best_pearson, model_st, dataset)
                
        print('\n===== FINAL (seed {}) best epoch {} | [VAL] pearson {:.4f} | [TEST] rmse {:.4f} mse {:.6f} pearson {:.4f} spearman {:.4f}'.format(seed, best_epoch, best_pearson, *best_test))
        draw_loss(train_losses, val_losses, str(loss_fig_name))
        draw_pearson(val_pearsons, str(pearson_fig_name))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='train model')
    parser.add_argument('--model', type=int, required=False, default=0, help='0: GINConvNet, 1: GATNet, 2: GAT_GCN, 3: GCNNet')
    parser.add_argument('--train_batch', type=int, required=False, default=1024,  help='Batch size training set')
    parser.add_argument('--val_batch', type=int, required=False, default=1024, help='Batch size validation set')
    parser.add_argument('--test_batch', type=int, required=False, default=1024, help='Batch size test set')
    parser.add_argument('--lr', type=float, required=False, default=1e-4, help='Learning rate')
    parser.add_argument('--num_epoch', type=int, required=False, default=100, help='Number of epoch')
    parser.add_argument('--log_interval', type=int, required=False, default=20, help='Log interval')
    parser.add_argument('--cuda_name', type=str, required=False, default="cuda:0", help='Cuda')
    parser.add_argument('--fold', type=int, required=False, default=1)
    parser.add_argument('--seed', type=int, required=False, default=42, help='Random seed for training')
    parser.add_argument('--ge_encoder', type=str, default='cnn', choices=['cnn', 'mlp'], help='Encoder cho GE')
    parser.add_argument('--fusion', type=str, default='concat', choices=['concat', 'gated', 'attention'], help='Cách fusion GE + Protein')
    parser.add_argument('--no_protein', action='store_true', help='Không dùng protein (GE-only)')
    parser.add_argument('--no_frag', action='store_true', help='Tắt FragGNN (chỉ AtomGNN như GraphDRP gốc)')

    args = parser.parse_args()

    modeling = [GINConvNet, GATNet, GAT_GCN, GCNNet][args.model]
    train_batch = args.train_batch
    val_batch = args.val_batch
    test_batch = args.test_batch
    lr = args.lr
    num_epoch = args.num_epoch
    log_interval = args.log_interval
    cuda_name = args.cuda_name

    model_kwargs, run_tag = None, ''
    if args.model == 0:
        model_kwargs = dict(ge_encoder=args.ge_encoder, fusion=args.fusion,
                            use_protein=not args.no_protein, use_frag=not args.no_frag)
        run_tag = '_' + args.ge_encoder + ('_noprot' if args.no_protein else '_' + args.fusion) + ('_nofrag' if args.no_frag else '')

    main(modeling, train_batch, val_batch, test_batch, lr, num_epoch, log_interval, cuda_name, args.fold, args.seed, model_kwargs, run_tag)
