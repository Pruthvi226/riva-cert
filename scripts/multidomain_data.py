"""Training-only metadata and bounded range reads for public benchmark archives."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
from time import sleep
from zipfile import ZipFile

ROOT = Path("runs/multidomain")
ASSETS = ROOT/"assets"
SPEC = Path("configs/multidomain_research.json")
BU = "https://csr.bu.edu/ftp/visda/2019/multi-source/"
WILD = "https://storage.googleapis.com/public-datasets-lila/iwildcam-2022/iwildcam-2022.zip"


def key(salt, text):
    return sha256(f"{salt}/{text}".encode()).digest()


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def domainnet_manifest(cfg):
    label = {c: 0 for c in cfg["negative_classes"]} | {c: 1 for c in cfg["positive_classes"]}
    selected, totals, hashes = {}, {}, {}
    for domain in cfg["domains"]:
        path = ASSETS/f"{domain}_train.txt"
        contents = path.read_bytes()
        hashes[domain] = sha256(contents).hexdigest()
        lines = [line.rsplit(maxsplit=1) for line in contents.decode("utf-8").splitlines() if line.strip()]
        groups = defaultdict(list)
        for name, _ in lines:
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or p.parts[0] != domain:
                raise ValueError("Unexpected DomainNet training path")
            if p.parent.name in label:
                groups[p.parent.name].append(name)
        rows = []
        for category in label:
            options = sorted(set(groups[category]), key=lambda x: key(cfg["role_salt"], x))
            limited = options[:cfg["domainnet_max_train_per_class_domain"]]
            for i, name in enumerate(limited):
                role = "pool" if i < int(.65*len(limited)) else "scoring" if i < int(.80*len(limited)) else "outcome"
                rows.append(dict(path=name, category=category, label=label[category], role=role))
        selected[domain] = rows
        totals[domain] = dict(training_paths=len(lines), duplicate_paths=len(lines)-len({n for n,_ in lines}),
                              binary_rows=sum(len(set(v)) for v in groups.values()),
                              class_support={c: len(set(groups[c])) for c in label},
                              planned_roles={role: [sum(r["role"]==role and r["label"]==j for r in rows) for j in (0,1)]
                                             for role in ("pool","scoring","outcome")})
    return selected, dict(domains=totals, train_manifest_sha256=hashes)


class RemoteArchive(io.RawIOBase):
    """A read-only, Content-Range-validated seekable ZIP source with a byte ceiling."""

    def __init__(self, url, limit):
        import requests

        self.url = url
        self.position = 0
        self.transferred = 0
        self.limit = limit
        with requests.get(url, params={"riva_range": "0-0"}, headers={"Range": "bytes=0-0"},
                          timeout=(15, 40), stream=True) as r:
            r.raise_for_status()
            if r.status_code != 206 or not r.headers["Content-Range"].startswith("bytes 0-0/"):
                raise OSError(f"Server does not support validated ranges for {url}")
            self.length = int(r.headers["Content-Range"].rsplit("/", 1)[-1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.length)[whence]+offset
        return self.position

    def span(self, start, end):
        import requests

        if start < 0 or end > self.length or start >= end:
            raise ValueError("Invalid archive range")
        expected = f"bytes {start}-{end-1}/{self.length}"
        query = {"riva_range": f"{start}-{end-1}"}
        for attempt in range(3):
            try:
                with requests.get(self.url, params=query, headers={"Range": f"bytes={start}-{end-1}"},
                                  timeout=(15, 45), stream=True) as r:
                    r.raise_for_status()
                    if r.status_code != 206 or r.headers.get("Content-Range") != expected:
                        raise OSError(f"Unexpected Content-Range for {expected}")
                    value = r.content
                    if len(value) != end-start:
                        raise OSError("Truncated archive range")
                    return value
            except (requests.RequestException, OSError):
                if attempt == 2:
                    raise
                sleep(1+attempt)

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.length, self.position+size)
        if end <= self.position:
            return b""
        if self.transferred+end-self.position > self.limit:
            raise OSError("Archive byte ceiling exceeded")
        value = self.span(self.position, end)
        self.transferred += len(value)
        self.position = end
        return value


def archive_members(url, names, limit, cache, *, workers=10):
    """Recover selected members only, verifying each through the ZIP reader's CRC."""
    index_path = cache.parent/(cache.stem+"-zip-index.json")
    if cache.exists():
        with ZipFile(cache) as local:
            if set(local.namelist()) == set(names) and local.testzip() is None:
                return json.loads(index_path.read_bytes())
    source = RemoteArchive(url, limit)
    with ZipFile(source) as archive:
        index = {v.filename: v for v in archive.infolist() if v.filename in names}
    if len(index) != len(names):
        raise ValueError(f"{url} lacks {len(names)-len(index)} requested training paths")
    ranges = []
    for member in sorted(index.values(), key=lambda m: m.header_offset):
        left = member.header_offset
        right = min(source.length, left+30+4*len(member.filename)+65535+member.compress_size)
        if ranges and left <= ranges[-1][1]+65536 and right-ranges[-1][0] <= 4*1024**2:
            ranges[-1][1] = max(ranges[-1][1], right)
            ranges[-1][2].append(member)
        else:
            ranges.append([left,right,[member]])
    part = cache.with_suffix(".part")
    recovered = set()
    if part.exists():
        with ZipFile(part) as existing:
            recovered = set(existing.namelist())
            if recovered - set(index) or existing.testzip() is not None:
                raise ValueError("Partial cache does not match the requested archive")
    pending = [span for span in ranges if any(m.filename not in recovered for m in span[2])]
    total = source.transferred+sum(b-a for a,b,_ in ranges)
    if total > limit:
        raise OSError(f"Planned ranges would exceed byte ceiling ({total} bytes)")

    def recover(span):
        import copy
        from zipfile import ZIP_STORED, ZipInfo
        left,right,members = span
        data = source.span(left,right)
        # Build a temporary in-memory central directory from publisher records. The
        # standard ZIP reader checks local names, compression and uncompressed CRCs.
        memory = io.BytesIO(data)
        with ZipFile(memory,"a") as subset:
            for m in members:
                moved = copy.copy(m)
                moved.header_offset -= left
                subset.filelist.append(moved)
                subset.NameToInfo[moved.filename] = moved
            marker = ZipInfo("range-marker")
            marker.compress_type = ZIP_STORED
            subset.writestr(marker,b"")
        with ZipFile(memory) as subset:
            return [(m.filename,subset.read(m.filename)) for m in members]

    result = dict(source=url, source_bytes=source.length, selected_members=len(index),
                  remote_ranges=len(ranges), requested_bytes=total-source.transferred,
                  central_directory_bytes=source.transferred, training_only=True)
    with ZipFile(part,"a") as out, ThreadPoolExecutor(workers) as pool:
        # Batch submissions to bound the queue of decoded images in memory.
        for i in range(0,len(pending),max(1,workers*3)):
            for pack in pool.map(recover,pending[i:i+workers*3]):
                for name, raw in pack:
                    if name not in recovered:
                        out.writestr(name,raw)
            if i % (workers*15) == 0:
                print(cache.name, i, len(pending), flush=True)
    save_json(index_path,result)
    part.replace(cache)
    return result


def iwildcam_metadata(path, cfg):
    with ZipFile(path) as source:
        name, = source.namelist()
        data = json.loads(source.read(name))
    invalid = {"human", "homo sapiens", "unknown", "unidentifiable"}
    category = {int(r["id"]):r["name"].lower().strip() for r in data["categories"]}
    labels = defaultdict(set)
    for row in data["annotations"]:
        labels[row["image_id"]].add(category[int(row["category_id"])])
    sequences = defaultdict(list)
    for r in data["images"]:
        sequences[str(r["location"]),str(r["seq_id"])].append(labels.get(r["id"], {"unknown"}))
    by_location = defaultdict(Counter)
    for (location,_), group in sequences.items():
        names = set().union(*group)
        if names & invalid:
            continue
        presence = bool(names-{"empty","blank"})
        by_location[location][int(presence)] += 1
    eligible = sum(min(x[0],x[1]) >= cfg["iwildcam_min_sequences_per_class_location"] for x in by_location.values())
    return dict(images=len(data["images"]), sequences=len(sequences), locations=len(by_location),
                marked_empty_categories=[name for name in category.values() if name in {"empty","blank"}],
                support_distribution=sorted((x[0],x[1]) for x in by_location.values()),
                locations_above_support_gate=eligible, archive_sha256=sha256(path.read_bytes()).hexdigest())


def pathology_metadata():
    import requests

    base = "https://api.gdc.cancer.gov/cases"
    counts, hashes = {}, {}
    for project in ("TCGA-LUAD", "TCGA-LUSC"):
        query = dict(filters=json.dumps({"op":"=","content":{"field":"project.project_id","value":project}}),
                     fields="submitter_id,project.project_id",size=1200,sort="submitter_id:asc")
        result=requests.get(base,params=query,timeout=25)
        result.raise_for_status()
        body=result.json()["data"]
        ids={row["submitter_id"] for row in body["hits"]}
        if len(ids)!=body["pagination"]["total"] or any(not i.startswith("TCGA-") or len(i.split("-"))!=3 for i in ids):
            raise ValueError("A project is incomplete or has an unexpected case key")
        counts[project]=Counter(i.split("-")[1] for i in ids)
        hashes[project]=sha256(result.content).hexdigest()
    a,b=counts.values()
    return dict(source=base,prospective_task="Histologic subtype LUAD vs LUSC using project-coded eligibility",
                cohort_counts={p:sum(c.values()) for p,c in counts.items()},site_codes={p:len(c) for p,c in counts.items()},
                site_counts_in_both_projects=sorted([(a[k],b[k]) for k in a.keys()&b.keys()],reverse=True),
                metadata_sha256=hashes)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("metadata", "domainnet", "pathology"))
    parser.add_argument("domain", nargs="?")
    args = parser.parse_args()
    cfg = json.loads(SPEC.read_bytes())
    if args.command == "pathology":
        save_json(ROOT/"pathology-metadata.json",pathology_metadata())
    elif args.command == "metadata":
        _, domainnet = domainnet_manifest(cfg)
        save_json(ROOT/"domainnet-metadata.json", domainnet)
        wild = ASSETS/"iwildcam-2022--train.public.json.zip"
        if wild.exists():
            save_json(ROOT/"iwildcam-metadata.json", iwildcam_metadata(wild, cfg))
    else:
        selected, _ = domainnet_manifest(cfg)
        domain = args.domain
        prefix = "groundtruth/" if domain in {"clipart","painting"} else ""
        url = BU+prefix+domain+".zip"
        ledger = archive_members(url, {r["path"] for r in selected[domain]}, cfg["max_remote_read_bytes_per_archive"],
                                 ASSETS/f"domainnet-{domain}.zip", workers=8)
        print(json.dumps(ledger), flush=True)
