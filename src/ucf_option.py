import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LIST_DIR = PROJECT_ROOT / 'list'
MODEL_DIR = PROJECT_ROOT / 'checkpoints'

parser = argparse.ArgumentParser(description='VadCLIP')
parser.add_argument('--seed', default=777, type=int)

parser.add_argument('--embed-dim', default=512, type=int)
parser.add_argument('--visual-length', default=256, type=int)
parser.add_argument('--visual-width', default=512, type=int)
parser.add_argument('--visual-head', default=1, type=int)
parser.add_argument('--visual-layers', default=2, type=int)
parser.add_argument('--attn-window', default=8, type=int)
parser.add_argument('--prompt-prefix', default=10, type=int)
parser.add_argument('--prompt-postfix', default=10, type=int)
parser.add_argument('--classes-num', default=14, type=int)

parser.add_argument('--max-epoch', default=4, type=int)
parser.add_argument('--model-path', default=str(MODEL_DIR / 'ucf_model.pth'))
parser.add_argument('--use-checkpoint', action='store_true')
parser.add_argument('--checkpoint-path', default=str(MODEL_DIR / 'ucf_checkpoint.pth'))
parser.add_argument('--batch-size', default=8, type=int)
parser.add_argument('--train-list', default=str(LIST_DIR / 'ucf_train.csv'))
parser.add_argument('--test-list', default=str(LIST_DIR / 'ucf_test.csv'))
parser.add_argument('--gt-path', default=str(LIST_DIR / 'gt_ucf.npy'))
parser.add_argument('--gt-segment-path', default=str(LIST_DIR / 'gt_segment_ucf.npy'))
parser.add_argument('--gt-label-path', default=str(LIST_DIR / 'gt_label_ucf.npy'))

parser.add_argument('--lr', default=2e-5)
parser.add_argument('--scheduler-rate', default=0.1)
parser.add_argument('--scheduler-milestones', default=[4, 8])
