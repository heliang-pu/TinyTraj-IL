import argparse
from tinytraj.piper import train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("output")
    args = p.parse_args()
    print("Training counts per head", train(args.manifest, args.output))
