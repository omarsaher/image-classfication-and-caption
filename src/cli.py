"""Command line entry point: python -m src.cli <command> --task <task> [options]

Commands                          tasks
  train           train a model from a config                  classification, caption, colorization
  tune            run Grid Search or Random Search             classification
  compare-tuning  compare Grid vs Random results               classification
  evaluate        scores of a checkpoint on val/test           classification, caption, colorization
                  (classification: accuracy, F1, confusion matrix;
                   caption: BLEU-1..4, ROUGE-L, CIDEr-D, examples, attention maps;
                   colorization: ab L1, PSNR, SSIM, LPIPS, colorfulness, examples)
  gradcam         Grad-CAM figures for correct and wrong predictions   classification
  compare-runs    plot several training runs on the same axes  classification, caption
  predict         species / caption / colors for one image     classification, caption, colorization

Any config value can be changed with --set key=value (dotted keys).
"""
import argparse
import json
from pathlib import Path

TASKS = ["classification", "caption"]
ALL_TASKS = TASKS + ["colorization"]     # tasks that can be trained, evaluated and used for prediction


def cmd_train(args):
    from src.utils.config import load_config

    if args.best_from and args.task != "classification":
        raise SystemExit("--best-from is only for classification")

    if args.task == "colorization":
        from src.colorization.train import train_colorizer

        train_colorizer(load_config(args.config, args.set))
        return

    if args.task == "caption":
        from src.captioning.train import train_captioner

        train_captioner(load_config(args.config, args.set))
        return

    from src.training.train_classifier import train_classifier
    from src.tuning.search import best_params

    overrides = []
    if args.best_from:
        params = best_params(args.best_from)
        print(f"Using best tuned hyperparameters: {params}")
        overrides += [f"{k}={v}" for k, v in params.items()]
    cfg = load_config(args.config, overrides + args.set)
    train_classifier(cfg)


def cmd_tune(args):
    from src.tuning.search import run_search
    from src.utils.config import load_config

    tune_cfg = load_config(args.config)
    run_search(tune_cfg, args.method, extra_overrides=args.set)


def cmd_compare_tuning(args):
    from src.tuning.search import compare_searches

    compare_searches(args.results_dir)


def cmd_evaluate(args):
    if args.task == "colorization":
        from src.colorization.evaluate import evaluate_colorizer

        evaluate_colorizer(args.checkpoint, args.split, args.set, args.output_dir)
        return

    if args.task == "caption":
        from src.captioning.evaluate import evaluate_captioner

        evaluate_captioner(args.checkpoint, args.split, args.set, args.output_dir, args.beam_size,
                           args.n_examples, args.n_attention)
        return

    from src.evaluation.evaluate import evaluate_checkpoint

    evaluate_checkpoint(args.checkpoint, args.split, args.set, args.output_dir)


def cmd_gradcam(args):
    from src.visualization.gradcam import run_gradcam

    run_gradcam(args.checkpoint, args.split, args.n_correct, args.n_wrong,
                args.set, args.output_dir)


def cmd_compare_runs(args):
    from src.visualization.plots import plot_run_comparison

    args.output = args.output or ("outputs/captioning/run_comparison.png" if args.task == "caption"
                                  else "outputs/classification/run_comparison.png")
    names = args.names or [Path(r).name for r in args.runs]
    if len(names) != len(args.runs):
        raise SystemExit("--names must have one name per run directory")
    histories = {}
    for name, run_dir in zip(names, args.runs):
        with open(Path(run_dir) / "history.json", "r", encoding="utf-8") as f:
            histories[name] = json.load(f)

    if args.task == "caption":
        from src.visualization.captions import plot_caption_run_comparison

        path = plot_caption_run_comparison(histories, args.output)
        for name, history in histories.items():
            best = max(history, key=lambda r: r["val_cider_d"])
            print(f"{name}: best val CIDEr-D {best['val_cider_d']:.4f} at epoch {best['epoch']} "
                  f"(BLEU-4 {best['val_bleu4']:.4f}, ROUGE-L {best['val_rouge_l']:.4f})")
        print(f"Saved comparison to {path}")
        return

    path = plot_run_comparison(histories, args.output)
    for name, history in histories.items():
        best = max(history, key=lambda r: r["val_acc"])
        print(f"{name}: best val acc {best['val_acc']:.4f} at epoch {best['epoch']} "
              f"(train acc {best['train_acc']:.4f})")
    print(f"Saved comparison to {path}")


def cmd_predict(args):
    if args.task == "colorization":
        from src.colorization.inference import predict_colorization

        if args.set:
            raise SystemExit("--set does not apply to colorization predict")
        predict_colorization(args.checkpoint, args.image, args.output)
        return

    if args.task == "caption":
        from src.captioning.evaluate import predict_caption

        predict_caption(args.checkpoint, args.image, args.beam_size, args.attention_out, args.set)
        return

    import torch
    from PIL import Image

    from src.data.transforms import build_eval_transform
    from src.models.checkpoint import load_classifier
    from src.utils.seed import get_device

    device = get_device()
    model, checkpoint = load_classifier(args.checkpoint, device)
    stats = checkpoint["norm_stats"]
    transform = build_eval_transform(checkpoint["config"]["data"], stats["mean"], stats["std"])
    image = transform(Image.open(args.image).convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(image), dim=1)[0]
    top = torch.topk(probs, args.topk)
    print(f"Top-{args.topk} predictions for {args.image}:")
    for rank, (p, idx) in enumerate(zip(top.values, top.indices), start=1):
        print(f"  {rank}. {checkpoint['class_names'][idx]:<35} {p.item():.3f}")


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, func, help_text, tasks=TASKS):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--task", required=True, choices=tasks)
        p.set_defaults(func=func)
        return p

    def add_set(p):
        p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                       help="override config values, e.g. train.lr=0.003")

    p = add("train", cmd_train, "train a model", ALL_TASKS)
    p.add_argument("--config", required=True)
    p.add_argument("--best-from", metavar="TUNING_DIR",
                   help="apply the best hyperparameters found by tuning in this directory")
    add_set(p)

    p = add("tune", cmd_tune, "hyperparameter search", ["classification"])
    p.add_argument("--config", required=True, help="tuning config, e.g. configs/tune_scratch.yaml")
    p.add_argument("--method", required=True, choices=["grid", "random"])
    add_set(p)

    p = add("compare-tuning", cmd_compare_tuning, "compare grid vs random search", ["classification"])
    p.add_argument("--results-dir", default="outputs/tuning")

    for name, func, help_text, tasks in (
        ("evaluate", cmd_evaluate, "evaluate a checkpoint", ALL_TASKS),
        ("gradcam", cmd_gradcam, "Grad-CAM figures", ["classification"]),
    ):
        p = add(name, func, help_text, tasks)
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--split", default="test", choices=["val", "test"])
        p.add_argument("--output-dir")
        add_set(p)
        if name == "gradcam":
            p.add_argument("--n-correct", type=int, default=8)
            p.add_argument("--n-wrong", type=int, default=8)
        else:
            p.add_argument("--beam-size", type=int,
                           help="caption: beam width, 1 = greedy (default: eval.beam_size of the config)")
            p.add_argument("--n-examples", type=int, default=8, help="caption: images in examples.png")
            p.add_argument("--n-attention", type=int, default=4, help="caption: attention figures to save")

    p = add("compare-runs", cmd_compare_runs, "compare training runs")
    p.add_argument("--runs", nargs="+", required=True, help="run directories with history.json")
    p.add_argument("--names", nargs="+", help="legend names, one per run")
    p.add_argument("--output", help="figure path (default: outputs/classification/run_comparison.png, "
                   "or outputs/captioning/run_comparison.png for captions)")

    p = add("predict", cmd_predict, "classify, caption or colorize one image", ALL_TASKS)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--topk", type=int, default=5, help="classification: number of species shown")
    p.add_argument("--beam-size", type=int, help="caption: beam width, 1 = greedy")
    p.add_argument("--attention-out", help="caption: save the per-word attention figure here")
    p.add_argument("--output", help="colorization: where to save the image "
                   "(default: outputs/colorization/predictions/<name>_colorized.png)")
    add_set(p)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
