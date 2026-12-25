#!/usr/bin/env python3
"""Launch one AWS spot instance to run one stage of Experiment C (experiment_c.py).
Ported + adapted from ../02-memristive-crossbar/infra/launch_study.py (the portfolio's house AWS pattern);
reuses the siblings' shared resources (bucket / IAM profile / security group / key).

Usage:
    python infra/launch_study.py --stage 1 --configs stage1_configs_a.json --run stage1a --dry-run
    python infra/launch_study.py --stage 1 --configs stage1_configs_a.json --run stage1a
    python infra/launch_study.py --stage 2 --run stage2 [--on-demand] [--hours 2]

A launch first copies the runtime modules (and the configs file) to s3://BUCKET/PREFIX/code/RUN/, so the
code a run used stays beside its results. Results: s3://BUCKET/PREFIX/out/RUN/rows.jsonl and run.log,
streamed every 30 s. Re-launching the same --run resumes: finished cells are not recomputed.
The instance terminates itself on exit and, whatever happens, after --hours.
"""
import argparse
import base64
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEMPLATE = os.path.join(HERE, "userdata.sh")

AMI = "resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
KEY_NAME = "3body-compute2"
SECURITY_GROUP = "sg-01db2d9932427a00a"
IAM_PROFILE = "3body-profile"
INSTANCE_TYPE = "c6i.8xlarge"             # 32 vCPU compute-optimized; CPU-bound numpy/scipy
BUCKET = "3body-compute-290318"
PREFIX = "coupled-learning-networks"

# Runtime modules the driver imports (uploaded flat). A superset of experiment_c.py's import closure --
# verified by tests/test_infra.py::test_modules_cover_import_closure.
MODULES = ["experiment_c.py", "audit.py", "baselines.py", "coupled_learning.py", "device_learning.py",
           "device_protocol.py", "mechanical_learning.py", "mechanical_solver.py", "network.py",
           "snap_device.py", "solver.py", "spring_network.py", "tasks.py"]


def job_name(stage):
    return f"coupled-learning-experiment-c-stage{stage}"


def render_userdata(stage, run, extra="", watchdog_s=7200):
    with open(TEMPLATE, "r", encoding="utf-8") as f:
        text = f.read().replace("\r\n", "\n")       # a CRLF shebang does not boot (Windows checkouts)
    for field, value in (("@@STAGE@@", str(int(stage))), ("@@RUN@@", run), ("@@EXTRA@@", extra),
                         ("@@WATCHDOG_S@@", str(int(watchdog_s)))):
        text = text.replace(field, value)
    if "@@" in text:
        raise ValueError("unfilled field in userdata template")
    return text


def upload_code(run, configs=None):
    files = [os.path.join(ROOT, m) for m in MODULES] + ([configs] if configs else [])
    for src in files:
        dst = f"s3://{BUCKET}/{PREFIX}/code/{run}/{os.path.basename(src)}"
        print(f"upload {os.path.basename(src)} -> {dst}")
        subprocess.run(["aws", "s3", "cp", src, dst, "--only-show-errors"], check=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=(1, 2, 3))
    ap.add_argument("--run", default=None, help="name of this run's S3 folder (default: stageN)")
    ap.add_argument("--configs", default=None, help="Stage 1: local JSON file of configurations")
    ap.add_argument("--hours", type=float, default=2.0, help="hard watchdog (default 2)")
    ap.add_argument("--instance-type", default=INSTANCE_TYPE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--on-demand", action="store_true", help="on-demand instead of spot")
    args = ap.parse_args(argv)

    run = args.run or f"stage{args.stage}"
    if not run.replace("-", "").replace("_", "").isalnum():
        raise SystemExit("--run must be letters, digits, - or _")
    if args.stage == 1 and not args.configs:
        raise SystemExit("--stage 1 needs --configs")
    extra = f"--configs {os.path.basename(args.configs)}" if args.configs else ""
    userdata = render_userdata(args.stage, run, extra, int(args.hours * 3600))
    market = "on-demand" if args.on_demand else "SPOT"

    if args.dry_run:
        print(f"[DRY RUN] would launch {args.instance_type} ({market}) for {job_name(args.stage)}")
        print(f"  userdata = {len(userdata)} bytes; watchdog {args.hours} h")
        print(f"  code -> s3://{BUCKET}/{PREFIX}/code/{run}/ ; results -> s3://{BUCKET}/{PREFIX}/out/{run}/")
        return 0

    upload_code(run, args.configs)
    cmd = [
        "aws", "ec2", "run-instances",
        "--image-id", AMI,
        "--instance-type", args.instance_type,
        "--key-name", KEY_NAME,
        "--security-group-ids", SECURITY_GROUP,
        "--iam-instance-profile", f"Name={IAM_PROFILE}",
        "--user-data", base64.b64encode(userdata.encode("utf-8")).decode("ascii"),
        "--tag-specifications",
        f"ResourceType=instance,Tags=[{{Key=Name,Value={job_name(args.stage)}}}]",
        "--instance-initiated-shutdown-behavior", "terminate",
        "--query", "Instances[0].InstanceId",
        "--output", "text",
    ]
    if not args.on_demand:
        cmd.extend(["--instance-market-options", json.dumps({
            "MarketType": "spot",
            "SpotOptions": {"SpotInstanceType": "one-time",
                            "InstanceInterruptionBehavior": "terminate"},
        })])
    print(f"Launching {args.instance_type} ({market}) for {job_name(args.stage)}, run {run}...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR: {res.stderr.strip()}")
        return 1
    iid = res.stdout.strip()
    print(f"Instance: {iid}")
    print(f"Watch:  aws ec2 describe-instances --instance-ids {iid} "
          f"--query 'Reservations[0].Instances[0].State.Name' --output text")
    print(f"Result: aws s3 ls s3://{BUCKET}/{PREFIX}/out/{run}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
