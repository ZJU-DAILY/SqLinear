# pylint: disable=wrong-import-position
import os
import sys
from argparse import ArgumentParser

sys.path.append(os.path.abspath(__file__ + '/../..'))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import basicts


def parse_args():
    parser = ArgumentParser(description='Evaluate SqLinear in the BasicTS framework.')
    parser.add_argument(
        '-cfg',
        '--config',
        default='baselines/SqLinear/SD_96_96.py',
        help='SqLinear configuration file',
    )
    parser.add_argument(
        '-ckpt',
        '--checkpoint',
        required=True,
        help='path to a trained SqLinear checkpoint',
    )
    parser.add_argument('-g', '--gpus', default='0')
    parser.add_argument('-d', '--device_type', default='gpu')
    parser.add_argument('-b', '--batch_size', default=None) # use the batch size in the config file

    return parser.parse_args()

if __name__ == '__main__':

    args = parse_args()

    basicts.launch_evaluation(cfg=args.config, ckpt_path=args.checkpoint, device_type=args.device_type, gpus=args.gpus, batch_size=args.batch_size)
