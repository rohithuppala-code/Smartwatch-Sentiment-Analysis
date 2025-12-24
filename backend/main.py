import argparse
from scripts.pipeline.train import run_train
from scripts.pipeline.evaluate import run_evaluate

def main():
    parser = argparse.ArgumentParser(description="v5 pipeline orchestrator")
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--use_huggingface', action='store_true', default=True)
    args = parser.parse_args()
    if not args.train and not args.evaluate:
        args.train = True
        args.evaluate = True
    if args.train: 
        run_train(use_huggingface=args.use_huggingface)
    if args.evaluate:
        run_evaluate(use_huggingface=args.use_huggingface)

if __name__ == '__main__':
    main()
