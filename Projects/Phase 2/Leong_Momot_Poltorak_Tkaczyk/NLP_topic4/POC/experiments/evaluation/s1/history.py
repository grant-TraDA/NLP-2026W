"""Replay or recompute the frozen development runs for S1."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[3]
MANIFEST_PATH = "POC/data/manifest.csv"
CRITERIA = ("L", "D", "E", "H")
LABELS = ("COMPLETE", "PARTIAL", "UNCLEAR", "ABSENT", "NOT_APPLICABLE")
SENTENCE_PAIRS = (
    ("05-sentence", "06-sentence-partial"),
    ("06-sentence-partial", "07-attribution"),
    ("07-attribution", "08-entity-registry"),
    ("06-sentence-partial", "a1-no-zones"),
    ("07-attribution", "a2-no-context"),
    ("09-docling-no-attribution", "09-docling"),
    ("09-docling-no-attribution", "09-docling-no-zones"),
    ("09-docling", "09-docling-no-context"),
)


def load(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive_path(stage):
    return ROOT / "archives" / f"{stage}.json.gz"


def archived(stage):
    return json.loads(gzip.decompress(archive_path(stage).read_bytes()))


def project_aggregation(s1, policy):
    if policy == "lexical-review":
        for criterion, label in s1["criteria"].items():
            states = {detail["status"] for key, detail in s1["details"].items()
                      if key.startswith(f"{criterion}-")}
            if label == "UNCLEAR" and states & {"PRESENT", "PARTIAL"}:
                s1["criteria"][criterion] = "PARTIAL"
    elif policy == "before-l-partial" and s1["criteria"]["L"] == "PARTIAL":
        s1["criteria"]["L"] = "UNCLEAR"


def snapshot(path, policy=None):
    """Retain S1 decisions, source locators, and provenance from a runner output."""
    summary = load(path / "summary.json")
    if summary["input_failures"]:
        raise ValueError(f"{path} has incomplete inputs")
    papers = {}
    for paper_id in summary["paper_ids"]:
        name = f"{paper_id}.json"
        file = path / "papers" / name
        result = load(file if file.is_file() else path / name)
        s1 = result["s1"]
        project_aggregation(s1, policy)
        ids = {hit["passage_id"] for detail in s1["details"].values() for hit in detail["evidence"]}
        evidence = {key: {field: value for field, value in result["evidence"][key].items() if field != "text"}
                    for key in sorted(ids)}
        for sentence in s1.get("sentences", []):
            sentence["text_sha256"] = digest(sentence.pop("text").encode())
        papers[paper_id] = {
            "sample_role": result["sample_role"],
            "scope": result["scope"],
            "pages_sha256": result["pages_sha256"],
            "passage_count": result["passage_count"],
            "s1": s1,
            "evidence_locators": evidence,
        }
    return {"recorded_settings": summary["settings"], "papers": papers}


def validate_inputs(papers, inputs):
    expected = {paper["id"]: paper["pages_sha256"] for paper in inputs["papers"]}
    if {key: item["pages_sha256"] for key, item in papers.items()} != expected:
        raise ValueError("The paper IDs or page digests differ from the frozen pilot inputs")


def verify_cache(cache, inputs):
    for paper in inputs["papers"]:
        path = cache / paper["id"] / "pages.json"
        if digest(path.read_bytes()) != paper["pages_sha256"]:
            raise ValueError(f"Page cache digest differs for {path}")


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def materialize(repo, revision, target, inputs):
    paths = git(repo, "ls-tree", "--name-only", revision, "--", "POC/experiments", "experiments")
    source = next(iter(paths.decode().splitlines()), None)
    if source is None:
        raise ValueError(f"No experiments directory at revision {revision}")
    experiments = target / source
    experiments.mkdir(parents=True)
    entries = git(repo, "ls-tree", "--name-only", f"{revision}:{source}").decode().splitlines()
    for name in entries:
        if name.endswith(".py"):
            (experiments / name).write_bytes(git(repo, "show", f"{revision}:{source}/{name}"))
    manifest = git(repo, "show", f"{revision}:{MANIFEST_PATH}")
    if digest(manifest) != inputs["manifest_sha256"]:
        raise ValueError(f"Pilot manifest digest differs at revision {revision}")
    path = target / MANIFEST_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(manifest)
    return experiments / "run.py"



def materialize_working_copy(repo, target, inputs, source_hashes):
    manifest = (repo / MANIFEST_PATH).read_bytes()
    if digest(manifest) != inputs["manifest_sha256"]:
        raise ValueError(f"Pilot manifest digest differs in {repo}")
    manifest_path = target / MANIFEST_PATH
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_bytes(manifest)

    path = Path("POC/experiments")
    experiments = target / path
    experiments.mkdir()
    for name, expected in source_hashes.items():
        file = repo / path / name
        payload = file.read_bytes()
        if digest(payload) != expected:
            raise ValueError(f"Source digest differs for {file}. Use the matching working copy or replay.")
        (experiments / name).write_bytes(payload)
    return experiments / "run.py"


def write_archive(path, result):
    with path.open("wb") as stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed:
            compressed.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")


def recompute(stage, config, args, inputs):
    if config["mode"] == "replay-only":
        raise ValueError(f"{stage} has no matching source snapshot. Run replay to restore its recorded predictions.")
    recorded = archived(stage)
    verify_cache(args.cache, inputs)
    raw = args.output.resolve() / "raw"
    with TemporaryDirectory(prefix="s1-history-") as temporary:
        target = Path(temporary)
        if config["mode"] == "working-copy":
            hashes = recorded["recorded_settings"]["source_sha256"]
            runner = materialize_working_copy(args.repo, target, inputs, hashes)
        else:
            runner = materialize(args.repo, config["revision"], target, inputs)
        subprocess.run([sys.executable, str(runner), "--method", "s1", "--cache-root", str(args.cache.resolve()),
                        "--output", str(raw), *config["args"]], check=True)
    result = snapshot(raw, config.get("aggregation"))
    validate_inputs(result["papers"], inputs)
    expected = recorded["papers"]
    different = [paper for paper, payload in result["papers"].items() if payload != expected.get(paper)]
    if different:
        raise ValueError(f"Recomputed payload differs for {', '.join(different)}. Raw output is in {raw}")
    write_archive(args.output / "snapshot.json.gz", result)
    print(f"{stage}: matched the archived S1 results for all {len(expected)} papers.")


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


def sentence_identities(rows):
    return [(row["sentence_id"], row["spans"], row["text_sha256"]) for row in rows]


def stage_inputs(config):
    return load(ROOT / "inputs" / config.get("inputs", "pilot.json"))


def index(stages, output):
    snapshots = {stage: archived(stage)["papers"] for stage in stages}
    criterion_rows, paper_rows, change_rows, comparison_rows, entity_rows = [], [], [], [], []
    for stage, papers in snapshots.items():
        validate_inputs(papers, stage_inputs(stages[stage]))
        for criterion in CRITERIA:
            counts = Counter(paper["s1"]["criteria"][criterion] for paper in papers.values())
            criterion_rows.append((stage, criterion, len(papers), *(counts[label] for label in LABELS)))
        for paper_id, paper in papers.items():
            s1 = paper["s1"]
            decisions = s1.get("sentences")
            lb = s1["details"]["L-b"]
            paper_rows.append((stage, paper_id, paper["sample_role"], *(s1["criteria"][key] for key in CRITERIA),
                               s1["details"]["L-a"]["status"], lb["status"], lb["hit_count"],
                               len(decisions) if decisions is not None else "",
                               sum(row["label"] == "LIMITATION" for row in decisions) if decisions is not None else ""))
            if "entity_registry" in s1:
                registry = s1["entity_registry"]
                entity_rows.append((stage, paper_id, registry["entity_count"], registry["mention_count"],
                                    sum(item["identity_rule"] == "ENT_EXACT_TYPED_NAME" for item in registry["entities"]),
                                    sum(item["ownership"] == "AMBIGUOUS" for item in registry["entities"])))
    for before, after in SENTENCE_PAIRS:
        counts = Counter()
        for paper_id, paper in snapshots[before].items():
            prior = paper["s1"]["sentences"]
            latest = snapshots[after][paper_id]["s1"]["sentences"]
            if sentence_identities(prior) != sentence_identities(latest):
                raise ValueError(f"Sentence alignment differs for {paper_id} between {before} and {after}")
            counts["aligned"] += len(prior)
            for old, new in zip(prior, latest):
                for field in ("ownership", "rhetorical_role", "predicate_attributions"):
                    if field in old and field in new:
                        counts[f"{field}_available"] += 1
                        counts[field] += old[field] != new[field]
                if old["label"] != new["label"]:
                    counts["added" if new["label"] == "LIMITATION" else "removed"] += 1
                    change_rows.append((before, after, paper_id, old["sentence_id"], new["section"], old["label"],
                                        new["label"], new.get("ownership", ""), " ".join(old["rule_ids"]),
                                        " ".join(new["rule_ids"])))
        comparison_rows.append((before, after, counts["aligned"], counts["added"], counts["removed"],
                                *(counts[field] if counts[f"{field}_available"] else ""
                                  for field in ("ownership", "rhetorical_role", "predicate_attributions"))))
    write_csv(output / "criteria.csv", ("stage", "criterion", "papers", *LABELS), criterion_rows)
    write_csv(output / "papers.csv", ("stage", "paper_id", "sample_role", *CRITERIA, "L-a", "L-b", "L-b hits",
                                      "sentences", "LIMITATION sentences"), paper_rows)
    write_csv(output / "sentence-changes.csv", ("before", "after", "paper_id", "sentence_id", "section", "old_label",
                                               "new_label", "new_ownership", "old_rules", "new_rules"), change_rows)
    write_csv(output / "comparisons.csv", ("before", "after", "aligned_sentences", "added_LIMITATION",
                                          "removed_LIMITATION", "changed_ownership", "changed_rhetorical_role",
                                          "changed_predicate_attributions"), comparison_rows)
    if entity_rows:
        write_csv(output / "entities.csv", ("stage", "paper_id", "entities", "mentions", "named_entities",
                                           "ambiguous_ownership"), entity_rows)


def main():
    stages = load(ROOT / "stages.json")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List stages and their source availability")
    for action in ("replay", "recompute"):
        command = commands.add_parser(action)
        command.add_argument("stage", choices=stages)
        command.add_argument("--output", required=True, type=Path, help="New output directory")
        if action == "recompute":
            command.add_argument("--repo", type=Path, default=PROJECT)
            command.add_argument("--cache", type=Path, help="Cache containing the exact input bytes for this stage")
    tables = commands.add_parser("index", help="Regenerate the CSV comparison tables from the archives")
    tables.add_argument("--output", required=True, type=Path, help="New directory for the tables")
    capture = commands.add_parser("capture", help="Extract an S1 snapshot from a completed pilot run")
    capture.add_argument("--run", required=True, type=Path)
    capture.add_argument("--inputs", type=Path, default=ROOT / "inputs/pilot.json")
    capture.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    try:
        if args.command == "list":
            for key, stage in stages.items():
                print(f"{key}\t{stage['mode']}\t{stage['title']}")
        elif args.command == "replay":
            result = archived(args.stage)
            validate_inputs(result["papers"], stage_inputs(stages[args.stage]))
            args.output.mkdir(parents=True)
            write_archive(args.output / "snapshot.json.gz", result)
            print(f"{args.stage}: restored {len(result['papers'])} paper results.")
        elif args.command == "recompute":
            config = stages[args.stage]
            if args.cache is None:
                args.cache = PROJECT / config.get("cache", "POC/data/assessment-pypdf")
                if "cache" not in config and not args.cache.exists():
                    args.cache = PROJECT / "POC/data/assessment"
            recompute(args.stage, config, args, stage_inputs(config))
        elif args.command == "capture":
            inputs = load(args.inputs)
            result = snapshot(args.run)
            validate_inputs(result["papers"], inputs)
            if result["recorded_settings"]["manifest_sha256"] != inputs["manifest_sha256"]:
                raise ValueError("The archived run used a different pilot manifest")
            args.output.mkdir(parents=True)
            write_archive(args.output / "snapshot.json.gz", result)
        else:
            args.output.mkdir(parents=True)
            index(stages, args.output)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
