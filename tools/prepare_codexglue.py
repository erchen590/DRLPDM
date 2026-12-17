import csv
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Set

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# https://github.com/<owner>/<repo>/blob/<sha>/<path>#L55-L72
PAT = re.compile(
    r"^https?://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/blob/(?P<sha>[^/]+)/(?P<path>.+)#L(?P<L1>\d+)-L(?P<L2>\d+)$"
)

def parse_ref(url: str):
    m = PAT.match(url.strip())
    if not m:
        return None
    return (
        m.group("owner"),
        m.group("repo"),
        m.group("sha"),
        m.group("path"),
        int(m.group("L1")),
        int(m.group("L2")),
    )

def read_urls(txt_path: Path) -> List[str]:
    urls = []
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s:
                urls.append(s)
    return urls

def slice_lines(file_text: str, l1: int, l2: int) -> str:
    lines = file_text.splitlines()
    if not lines:
        return ""
    l1 = max(1, l1)
    l2 = max(l1, l2)
    if l1 > len(lines):
        return ""
    l2 = min(l2, len(lines))
    return "\n".join(lines[l1 - 1 : l2]).strip()

def write_csv(pairs: List[Tuple[str, str]], out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["nl", "code"])
        w.writerows(pairs)

def run_cmd(cmd: List[str], cwd: Optional[Path] = None):
    """
    Run a command and raise with useful stderr if it fails.
    """
    p = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}\n"
            f"cwd={cwd}\n"
            f"stdout:\n{p.stdout[-2000:]}\n"
            f"stderr:\n{p.stderr[-2000:]}\n"
        )
    return p

def ensure_repo_checkout(repos_root: Path, owner: str, repo: str, sha: str) -> Path:
    """
    Robust: clone directly into target dir and checkout sha.
    Target layout:
      repos_root/<owner>__<repo>/<sha>/
    This avoids git worktree state pollution.
    """
    target = repos_root / f"{owner}__{repo}" / sha
    if (target / ".git").exists() or (target / ".git").is_dir():
        return target
    if target.exists() and not (target / ".git").exists():
        # leftover partial dir
        shutil.rmtree(target, ignore_errors=True)

    target.parent.mkdir(parents=True, exist_ok=True)

    # clone (no need to download full history is ideal, but sha checkout requires commit;
    clone_cmd = ["git", "clone", f"https://github.com/{owner}/{repo}.git", str(target)]
    run_cmd(clone_cmd)

    # checkout sha
    run_cmd(["git", "checkout", sha], cwd=target)
    return target

def build_pairs_auto_repos(
    urls: List[str],
    repos_root: Path,
    max_rows: int,
    top_repo_limit: int = 10,
    allowed_repos: Optional[Set[Tuple[str, str]]] = None,
):
    """
    - Parse URLs
    - Pick top repos
    - Clone+checkout each repo@sha locally
    - Slice code snippets
    """
    parsed = []
    bad = 0
    repo_counter = Counter()

    for u in urls:
        ref = parse_ref(u)
        if ref is None:
            bad += 1
            continue
        owner, repo, sha, path, l1, l2 = ref
        parsed.append((u, owner, repo, sha, path, l1, l2))
        repo_counter[(owner, repo)] += 1

    top_repos = [x for x, _ in repo_counter.most_common(top_repo_limit)]
    if allowed_repos is not None:
        # keep those that appear in this split AND in allowlist
        filtered = [r for r in top_repos if r in allowed_repos]
        top_repos = filtered if filtered else list(allowed_repos)

    top_set = set(top_repos)

    print(f"[repo] top_{top_repo_limit} repos:")
    for (o, r) in top_repos:
        print(f"  - {o}/{r}: {repo_counter.get((o,r), 0)} urls")

    # group by (owner, repo, sha)
    by_repo_sha: Dict[Tuple[str, str, str], List[Tuple]] = defaultdict(list)
    for item in parsed:
        u, owner, repo, sha, path, l1, l2 = item
        if (owner, repo) not in top_set:
            continue
        by_repo_sha[(owner, repo, sha)].append(item)

    file_cache: Dict[str, str] = {}
    pairs: List[Tuple[str, str]] = []

    stat = {
        "total_urls": len(urls),
        "bad_url": bad,
        "parsed_ok": len(parsed),
        "selected_repos": len(top_repos),
        "repo_sha_groups": len(by_repo_sha),
        "repos_used": 0,
        "considered_urls": 0,
        "missing_file": 0,
        "empty_slice": 0,
        "ok": 0,
        "top_repo_limit": top_repo_limit,
    }

    repo_items = list(by_repo_sha.items())
    if tqdm is not None:
        repo_items = tqdm(repo_items, desc="repos", total=len(repo_items))

    for (owner, repo, sha), items in repo_items:
        try:
            repo_dir = ensure_repo_checkout(repos_root, owner, repo, sha)
        except Exception as e:
            # print the real reason (previous version swallowed it)
            print(f"[WARN] failed checkout {owner}/{repo}@{sha[:7]}: {e}")
            continue

        stat["repos_used"] += 1

        it = items
        if tqdm is not None:
            it = tqdm(items, desc=f"{owner}/{repo}@{sha[:7]}", leave=False)

        for item in it:
            u, owner, repo, sha, rel_path, l1, l2 = item
            stat["considered_urls"] += 1

            local_path = (repo_dir / rel_path).resolve()
            if not local_path.exists():
                stat["missing_file"] += 1
                continue

            key = str(local_path)
            if key not in file_cache:
                try:
                    file_cache[key] = local_path.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    stat["missing_file"] += 1
                    continue

            code = slice_lines(file_cache[key], l1, l2)
            if not code:
                stat["empty_slice"] += 1
                continue

            pairs.append((u, code))
            stat["ok"] += 1

            if max_rows and len(pairs) >= max_rows:
                return pairs, stat, top_repos

    return pairs, stat, top_repos

def main():
    proj_root = Path(__file__).resolve().parents[1]
    src_dir = proj_root / "data" / "codexglue"

    train_txt = src_dir / "train.txt"
    valid_txt = src_dir / "valid.txt"

    repos_root = src_dir / "repos"
    repos_root.mkdir(parents=True, exist_ok=True)

    out_dir = proj_root / "data_prepared"
    out_train = out_dir / "codexglue_train.csv"
    out_val = out_dir / "codexglue_val.csv"

    # budgets (paper + RL friendly)
    MAX_TRAIN = 20000
    MAX_VAL = 2000
    TOP_REPOS = 10

    train_urls = read_urls(train_txt)
    val_urls = read_urls(valid_txt)
    print(f"[load] train_urls={len(train_urls)} valid_urls={len(val_urls)}")

    # train: pick top repos from train
    train_pairs, train_stat, train_top = build_pairs_auto_repos(
        train_urls, repos_root=repos_root, max_rows=MAX_TRAIN, top_repo_limit=TOP_REPOS
    )
    print("[stat] train:", train_stat)

    if len(train_pairs) == 0:
        raise RuntimeError("Train pairs is empty. Check git connectivity or URL format.")

    # val: restrict to train repos (no new cloning)
    allowed = set(train_top)
    val_pairs, val_stat, val_top = build_pairs_auto_repos(
        val_urls, repos_root=repos_root, max_rows=MAX_VAL, top_repo_limit=TOP_REPOS, allowed_repos=allowed
    )
    print("[stat] val  :", val_stat)

    if len(val_pairs) == 0:
        print("[WARN] valid.txt has zero overlap with selected train repos. "
              "Fallback: split validation from train_pairs with a fixed ratio (90/10).")

        import random
        rnd = random.Random(42)  # fixed seed for reproducibility
        idx = list(range(len(train_pairs)))
        rnd.shuffle(idx)

        # take at most MAX_VAL, but also cap to 10% of train to avoid empty train
        desired = MAX_VAL if MAX_VAL else 2000
        val_size = min(desired, max(1, int(0.1 * len(train_pairs))))

        val_idx = set(idx[:val_size])
        new_train = []
        new_val = []
        for i, item in enumerate(train_pairs):
            (new_val if i in val_idx else new_train).append(item)

        train_pairs = new_train
        val_pairs = new_val

        if len(train_pairs) == 0 and len(val_pairs) > 1:
            train_pairs.append(val_pairs.pop())

        print(f"[fallback] new train_rows={len(train_pairs)} val_rows={len(val_pairs)}")

    write_csv(train_pairs, out_train)
    write_csv(val_pairs, out_val)

    print(f"[OK] wrote train CSV: {out_train} rows={len(train_pairs)}")
    print(f"[OK] wrote val   CSV: {out_val} rows={len(val_pairs)}")

    # meta for paper
    meta_path = out_dir / "codexglue_data_meta.txt"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write("Repos used for train (top):\n")
        for o, r in train_top:
            f.write(f"- {o}/{r}\n")
        f.write("\nNote: validation is restricted to train repos; if no overlap, it is split from train.\n")
    print(f"[OK] wrote meta: {meta_path}")

if __name__ == "__main__":
    main()
