import argparse

parser = argparse.ArgumentParser(description='PlasticFusion-VAD')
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

parser.add_argument('--log_dir', type=str, default='./logs', help='Directory to save training logs')
parser.add_argument('--max-epoch', default=10, type=int)
parser.add_argument('--model-path', default='model/ucf.pth')
parser.add_argument('--use-checkpoint', action='store_true')
parser.add_argument('--checkpoint-path', default='model/ucf_checkpoint.pth')
parser.add_argument('--batch-size', default=8, type=int)
parser.add_argument('--train-list', default='list/ucf_train.csv')
parser.add_argument('--test-list', default='list/ucf_test.csv')
parser.add_argument('--gt-path', default='list/gt_ucf.npy')

parser.add_argument('--lr', type=float, default=2e-5)
parser.add_argument('--scheduler-rate', type=float, default=0.1)
parser.add_argument('--scheduler-milestones', type=int, nargs='+', default=[4, 8])