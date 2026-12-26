#!/usr/bin/env python3
"""Launch one AWS spot instance to run one stage of Experiment C (experiment_c.py).
Ported + adapted from ../02-memristive-crossbar/infra/launch_study.py (the portfolio's house AWS pattern);
reuses the siblings' shared resources (bucket / IAM profile / security group / key).

Usage:
    python infra/launch_study.py --stage 1 --configs stage1_configs_a.json --run stage1a --dry-run
    python infra/launch_study.py --stage 1 --configs stage1_configs_a.json --run stage1a
    python infra/launch_study.py --stage 2 --run stage2 [--on-demand] [--hours 2]

A launch first copies the runtime modules (and the configs file) to s3://BUCKET/PREFIX/code/RUN/, with a
CODE_VERSION file naming the commit they are; the driver stamps that onto every row it writes. A launch is
refused unless the Python files are exactly a commit (--allow-dirty overrides, and the rows then say so):
re-launching a --run replaces the code stored beside it, so the commit in each row is the lasting record.
Results: s3://BUCKET/PREFIX/out/RUN/rows.jsonl and run.log, streamed every 30 s. Re-launching the same
--run resumes: finished cells are not recomputed.
The instance terminates itself on exit and, whatever happens, after --hours.
"""
import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile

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


# --run and the configs file's name are written into the boot script, which a root shell executes.
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def code_version():
    """The commit of the code about to be uploaded (experiment_c.code_version holds the one definition)."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from experiment_c import code_version as version
    return version(ROOT)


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


def upload_code(run, configs=None, version="unknown"):
    with tempfile.TemporaryDirectory() as tmp:
        stamp = os.path.join(tmp, "CODE_VERSION")       # read by experiment_c.code_version on the instance
        with open(stamp, "w", encoding="utf-8") as f:
            f.write(version + "\n")
        files = [os.path.join(ROOT, m) for m in MODULES] + ([configs] if configs else []) + [stamp]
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
    ap.add_argument("--allow-dirty", action="store_true",
                    help="launch even if the Python files are not exactly a commit (rows are stamped +dirty)")
    args = ap.parse_args(argv)

    run = args.run or f"stage{args.stage}"
    if not run.replace("-", "").replace("_", "").isalnum():
        raise SystemExit("--run must be letters, digits, - or _")
    if args.stage == 1 and not args.configs:
        raise SystemExit("--stage 1 needs --configs")
    if args.configs and not SAFE_NAME.fullmatch(os.path.basename(args.configs)):
        raise SystemExit("--configs: the file's own name must be letters, digits, . - or _ "
                         "(it is written into the boot script)")
    extra = f"--configs {os.path.basename(args.configs)}" if args.configs else ""
    userdata = render_userdata(args.stage, run, extra, int(args.hours * 3600))
    market = "on-demand" if args.on_demand else "SPOT"

    if args.dry_run:
        print(f"[DRY RUN] would launch {args.instance_type} ({market}) for {job_name(args.stage)}")
        print(f"  userdata = {len(userdata)} bytes; watchdog {args.hours} h")
        print(f"  code -> s3://{BUCKET}/{PREFIX}/code/{run}/ ; results -> s3://{BUCKET}/{PREFIX}/out/{run}/")
        return 0

    version = code_version()
    if not args.allow_dirty and not re.fullmatch(r"[0-9a-f]{40}", version):
        raise SystemExit(f"the code to upload is not a clean commit ({version}). Commit first, so that every "
                         "row can name the code that produced it, or pass --allow-dirty.")
    print(f"code version {version}")
    upload_code(run, args.configs, version)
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
