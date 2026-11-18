import math
import os
import time
from contextlib import nullcontext
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import argparse
import numpy as np
import configparser
from tqdm import tqdm

from models.model import SqLinear
from lib.utils import log_string, loadData, _compute_loss, metric

def ensure_parent_dir(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

def build_parser(config):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help='configuration file')
    parser.add_argument("--mode", type=str, choices=["train", "test"], default="test",
                        help='run mode')
    parser.add_argument("--disable_amp", action="store_true",
                        help='disable automatic mixed precision on CUDA')

    parser.add_argument('--cuda', type=str, default=config.get('train', 'cuda'))
    parser.add_argument('--seed', type=int, default=config.getint('train', 'seed'))
    parser.add_argument('--batch_size', type=int, default=config.getint('train', 'batch_size'))
    parser.add_argument('--max_epoch', type=int, default=config.getint('train', 'max_epoch'))
    parser.add_argument('--learning_rate', type=float, default=config.getfloat('train', 'learning_rate'))
    parser.add_argument('--weight_decay', type=float, default=config.getfloat('train', 'weight_decay'))
    parser.add_argument('--patience', type=int, default=config.getint('train', 'patience'))

    parser.add_argument('--input_len', type=int, default=config.getint('data', 'input_len'))
    parser.add_argument('--output_len', type=int, default=config.getint('data', 'output_len'))
    parser.add_argument('--train_ratio', type=float, default=config.getfloat('data', 'train_ratio'))
    parser.add_argument('--test_ratio', type=float, default=config.getfloat('data', 'test_ratio'))

    parser.add_argument('--layers', type=int, default=config.getint('param', 'layers'))
    parser.add_argument('--tem_patchsize', type=int, default=config.getint('param', 'tps'))
    parser.add_argument('--tem_patchnum', type=int, default=config.getint('param', 'tpn'))
    parser.add_argument('--spa_patchsize', type=int, default=config.getint('param', 'capacity'))
    parser.add_argument('--spa_patchnum', type=int, default=config.getint('param', 'patchnum'))
    parser.add_argument('--node_num', type=int, default=config.getint('param', 'nodes'))
    parser.add_argument('--tod', type=int, default=config.getint('param', 'tod'))
    parser.add_argument('--dow', type=int, default=config.getint('param', 'dow'))
    parser.add_argument('--input_dims', type=int, default=config.getint('param', 'id'))
    parser.add_argument('--node_dims', type=int, default=config.getint('param', 'nd'))
    parser.add_argument('--tod_dims', type=int, default=config.getint('param', 'td'))
    parser.add_argument('--dow_dims', type=int, default=config.getint('param', 'dd'))
    parser.add_argument('--mlp_ratio', type=float, default=config.getfloat('param', 'mlp_ratio'))
    parser.add_argument('--rank', type=int, default=config.getint('param', 'rank'))

    parser.add_argument('--traffic_file', default=config.get('file', 'traffic'))
    parser.add_argument('--meta_file', default=config.get('file', 'meta'))
    parser.add_argument('--adj_file', default=config.get('file', 'adj'))
    parser.add_argument('--model_file', default=config.get('file', 'model'))
    parser.add_argument('--log_file', default=config.get('file', 'log'))
    return parser

def autocast_context(enabled, device_type):
    if not enabled or device_type != "cuda":
        return nullcontext()
    try:
        return torch.amp.autocast(device_type=device_type, enabled=True)
    except AttributeError:
        return torch.cuda.amp.autocast(enabled=True)

def build_grad_scaler(enabled):
    if not enabled:
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except AttributeError:
        return torch.cuda.amp.GradScaler(enabled=True)

def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def bytes_to_gib(num_bytes):
    return num_bytes / (1024 ** 3)

def get_peak_gpu_memory(device):
    if device.type != "cuda":
        return None, None
    allocated = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    return bytes_to_gib(allocated), bytes_to_gib(reserved)

class Solver(object):
    DEFAULTS = {}

    def __init__(self, config, log):
        self.__dict__.update(Solver.DEFAULTS, **config)
        self.log = log

        log_string(self.log, '\n------------ Loading Data -------------')
        data_start = time.time()
        self.trainX, self.trainY, self.trainXTE, self.trainYTE,\
        self.valX, self.valY, self.valXTE, self.valYTE,\
        self.testX, self.testY, self.testXTE, self.testYTE,\
        self.mean, self.std,\
        self.ori_parts_idx, self.reo_parts_idx, self.reo_all_idx = loadData(
                                        self.traffic_file, self.meta_file,
                                        self.input_len, self.output_len,
                                        self.train_ratio, self.test_ratio,
                                        self.adj_file,
                                        self.tod, self.dow,
                                        self.spa_patchsize, self.log)
        log_string(self.log, f'Data loading time: {time.time() - data_start:.2f} sec')
        log_string(self.log, '------------ End -------------\n')
        self.validate_runtime_config()

        self.best_epoch = 0

        self.device = torch.device(f"cuda:{self.cuda}" if torch.cuda.is_available() else "cpu")
        self.use_amp = self.device.type == "cuda" and not self.disable_amp
        self.scaler = build_grad_scaler(self.use_amp)
        print(self.device)
        
        self.build_model()

    def validate_runtime_config(self):
        if self.tem_patchsize * self.tem_patchnum != self.input_len:
            raise ValueError(
                f"Temporal patch mismatch: tem_patchsize * tem_patchnum = "
                f"{self.tem_patchsize} * {self.tem_patchnum} != input_len {self.input_len}."
            )
        if self.trainX.shape[2] != self.node_num:
            raise ValueError(
                f"Node count mismatch: config node_num={self.node_num}, "
                f"but loaded data has {self.trainX.shape[2]} nodes."
            )
        reordered_len = len(self.reo_all_idx)
        if len(self.ori_parts_idx) != reordered_len or len(self.reo_parts_idx) != reordered_len:
            raise ValueError("Reorder index lengths are inconsistent.")
        if len(np.unique(self.reo_all_idx)) != self.node_num:
            raise ValueError("Spatial reorder indices must cover each node exactly once.")
        if self.spa_patchnum * self.spa_patchsize != reordered_len:
            raise ValueError(
                f"Spatial patch mismatch: spa_patchnum * spa_patchsize = "
                f"{self.spa_patchnum} * {self.spa_patchsize} != reordered node count {reordered_len}."
            )
        if self.output_len != self.trainY.shape[1]:
            raise ValueError(
                f"Output length mismatch: config output_len={self.output_len}, "
                f"but labels use horizon {self.trainY.shape[1]}."
            )
        if self.std == 0:
            raise ValueError("Training data standard deviation is zero; normalization would divide by zero.")
    
    def build_model(self):
        self.model = SqLinear(self.tem_patchsize, self.tem_patchnum,
                            self.node_num, self.spa_patchsize, self.spa_patchnum,
                            self.tod, self.dow,
                            self.layers,
                            self.input_dims, self.node_dims, self.tod_dims, self.dow_dims,
                            self.ori_parts_idx, self.reo_parts_idx, self.reo_all_idx,
                            output_len=self.output_len,
                            rank=self.rank,
                            mlp_ratio=self.mlp_ratio).to(self.device)

        self.optimizer = torch.optim.AdamW(self.model.parameters(),
                                        lr=self.learning_rate,weight_decay=self.weight_decay)

        try:
            self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=self.patience,
                verbose=True
            )
        except TypeError:
            self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=self.patience
            )

        log_string(self.log, '------------ Parameters -------------\n')
        log_string(self.log, f'Parameters: {self.model.get_n_param():,}')
        param_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        log_string(self.log, f'Model size: {param_bytes / (1024 ** 2):.2f} MB')
        log_string(self.log, f'AMP Enabled: {self.use_amp}')
        if self.device.type == "cuda":
            device_name = torch.cuda.get_device_name(self.device)
            total_memory = bytes_to_gib(torch.cuda.get_device_properties(self.device).total_memory)
            log_string(self.log, f'GPU: {device_name} ({total_memory:.2f} GiB)')
        else:
            log_string(self.log, 'GPU: not used')
        log_string(self.log, '------------ End -------------\n\n')

    def vali(self):
        self.model.eval()
        num_val = self.valX.shape[0]
        pred = []
        label = []

        num_batch = math.ceil(num_val / self.batch_size)
        with torch.inference_mode():
            for batch_idx in range(num_batch):
                start_idx = batch_idx * self.batch_size
                end_idx = min(num_val, (batch_idx + 1) * self.batch_size)

                X = self.valX[start_idx : end_idx]
                Y = self.valY[start_idx : end_idx]
                TE = torch.from_numpy(self.valXTE[start_idx : end_idx]).to(self.device, non_blocking=True)
                NormX = torch.from_numpy((X-self.mean)/self.std).to(self.device, non_blocking=True)

                with autocast_context(self.use_amp, self.device.type):
                    y_hat = self.model(NormX, TE)

                pred.append(y_hat.float().cpu().numpy()*self.std+self.mean)
                label.append(Y)
        
        pred = np.concatenate(pred, axis = 0)
        label = np.concatenate(label, axis = 0)

        maes = []
        rmses = []
        mapes = []

        for i in range(pred.shape[1]):
            mae, rmse , mape = metric(pred[:,i,:], label[:,i,:])
            maes.append(mae)
            rmses.append(rmse)
            mapes.append(mape)
            log_string(self.log,'step %d, mae: %.4f, rmse: %.4f, mape: %.4f' % (i+1, mae, rmse, mape))
        
        mae, rmse, mape = metric(pred, label)
        maes.append(mae)
        rmses.append(rmse)
        mapes.append(mape)
        log_string(self.log, 'average, mae: %.4f, rmse: %.4f, mape: %.4f' % (mae, rmse, mape))
        
        return np.stack(maes, 0), np.stack(rmses, 0), np.stack(mapes, 0)

    def train(self):
        log_string(self.log, "======================TRAIN MODE======================")
        min_loss = 10000000.0
        num_train = self.trainX.shape[0]

        current_lr = self.learning_rate
        decay_epochs = [] 

        for epoch in tqdm(range(1,self.max_epoch+1)):
            self.model.train()
            train_l_sum, batch_count = 0.0, 0
            permutation = np.random.permutation(num_train)
            num_batch = math.ceil(num_train / self.batch_size)
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            sync_device(self.device)
            train_start = time.time()
            with tqdm(total=num_batch) as pbar:
                for batch_idx in range(num_batch):
                    start_idx = batch_idx * self.batch_size
                    end_idx = min(num_train, (batch_idx + 1) * self.batch_size)
                    batch_indices = permutation[start_idx : end_idx]

                    X = self.trainX[batch_indices]
                    Y = self.trainY[batch_indices]
                    TE = torch.from_numpy(self.trainXTE[batch_indices]).to(self.device, non_blocking=True)
                    NormX = torch.from_numpy((X-self.mean)/self.std).to(self.device, non_blocking=True)
                    
                    Y = torch.from_numpy(Y).to(self.device, non_blocking=True)
                    
                    self.optimizer.zero_grad(set_to_none=True)

                    with autocast_context(self.use_amp, self.device.type):
                        y_hat = self.model(NormX, TE)
                        loss = _compute_loss(Y, y_hat*self.std+self.mean)

                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5)
                        self.optimizer.step()
                    
                    train_l_sum += loss.item()

                    batch_count += 1
                    pbar.update(1)
            sync_device(self.device)
            train_time = time.time() - train_start
            log_string(self.log, 'epoch %d, lr %.6f, loss %.4f, time %.1f sec, throughput %.2f samples/sec'
                % (epoch, self.optimizer.param_groups[0]['lr'], train_l_sum / batch_count, train_time, num_train / train_time))
            if self.device.type == "cuda":
                peak_allocated, peak_reserved = get_peak_gpu_memory(self.device)
                log_string(self.log, 'train peak gpu memory: allocated %.2f GiB, reserved %.2f GiB'
                    % (peak_allocated, peak_reserved))
            val_start = time.time()
            mae, rmse, mape = self.vali()
            val_time = time.time() - val_start
            log_string(self.log, 'validation time %.2f sec' % val_time)
            self.lr_scheduler.step(mae[-1])

            new_lr = self.optimizer.param_groups[0]['lr']
            if new_lr != current_lr:
                log_string(self.log, f'Learning rate reduced at epoch {epoch}. New LR: {new_lr:.6f}')
                decay_epochs.append(epoch) 
                current_lr = new_lr

            if mae[-1] < min_loss:
                self.best_epoch = epoch
                min_loss = mae[-1]
                ensure_parent_dir(self.model_file)
                torch.save(self.model.state_dict(), self.model_file)
                if epoch > 30:
                    self.test()
        
        log_string(self.log, f'Best epoch is: {self.best_epoch}')

    def test(self):
        log_string(self.log, "======================TEST MODE======================")
        self.model.load_state_dict(torch.load(self.model_file, map_location=self.device))
        self.model.eval()
        num_val = self.testX.shape[0]
        pred = []
        label = []
        total_inference_time = 0.0
        total_samples = 0

        num_batch = math.ceil(num_val / self.batch_size)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        sync_device(self.device)
        loop_start = time.time()
        with torch.inference_mode():
            for batch_idx in range(num_batch):
                start_idx = batch_idx * self.batch_size
                end_idx = min(num_val, (batch_idx + 1) * self.batch_size)

                X = self.testX[start_idx : end_idx]
                Y = self.testY[start_idx : end_idx]
                TE = torch.from_numpy(self.testXTE[start_idx : end_idx]).to(self.device, non_blocking=True)
                NormX = torch.from_numpy((X-self.mean)/self.std).to(self.device, non_blocking=True)

                sync_device(self.device)
                inference_start = time.time()
                with autocast_context(self.use_amp, self.device.type):
                    y_hat = self.model(NormX, TE)
                sync_device(self.device)
                inference_end = time.time()
                    
                batch_inference_time = inference_end - inference_start
                total_inference_time += batch_inference_time
                total_samples += X.shape[0]

                pred.append(y_hat.float().cpu().numpy()*self.std+self.mean)
                label.append(Y)
        sync_device(self.device)
        total_eval_time = time.time() - loop_start
        
        pred = np.concatenate(pred, axis = 0)
        label = np.concatenate(label, axis = 0)

        maes = []
        rmses = []
        mapes = []

        for i in range(pred.shape[1]):
            mae, rmse , mape = metric(pred[:,i,:], label[:,i,:])
            maes.append(mae)
            rmses.append(rmse)
            mapes.append(mape)
            log_string(self.log,'step %d, mae: %.4f, rmse: %.4f, mape: %.4f' % (i+1, mae, rmse, mape))
        
        mae, rmse, mape = metric(pred, label)
        maes.append(mae)
        rmses.append(rmse)
        mapes.append(mape)
        log_string(self.log, 'average, mae: %.4f, rmse: %.4f, mape: %.4f' % (mae, rmse, mape))
        if total_inference_time > 0:
            log_string(self.log, 'forward throughput: %.2f samples/sec, avg latency: %.3f ms/sample'
                % (total_samples / total_inference_time, total_inference_time * 1000 / total_samples))
        if total_eval_time > 0:
            log_string(self.log, 'end-to-end throughput: %.2f samples/sec, total time: %.2f sec'
                % (total_samples / total_eval_time, total_eval_time))
        if self.device.type == "cuda":
            peak_allocated, peak_reserved = get_peak_gpu_memory(self.device)
            log_string(self.log, 'test peak gpu memory: allocated %.2f GiB, reserved %.2f GiB'
                % (peak_allocated, peak_reserved))
        
        return np.stack(maes, 0), np.stack(rmses, 0), np.stack(mapes, 0)
        
if __name__ == '__main__':
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=str, required=True, help='configuration file')
    config_args, _ = config_parser.parse_known_args()

    config = configparser.ConfigParser()
    if not config.read(config_args.config):
        raise FileNotFoundError(f'Configuration file not found: {config_args.config}')

    parser = build_parser(config)
    args = parser.parse_args()

    ensure_parent_dir(args.log_file)
    ensure_parent_dir(args.model_file)

    with open(args.log_file, 'w') as log:
        if args.seed is not None:
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(args.seed)
            torch.backends.cudnn.deterministic = True
        
        log_string(log, '------------ Options -------------')
        for k, v in vars(args).items():
            log_string(log, '%s: %s' % (str(k), str(v)))
        log_string(log, '-------------- End ----------------')

        solver = Solver(vars(args), log)

        if args.mode == 'train':
            solver.train()
        else:
            solver.test()
