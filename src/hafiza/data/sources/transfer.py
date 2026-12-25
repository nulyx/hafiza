"""Download many archive members at once with one progress bar."""

import zipfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from hafiza.data.sources.remote_zip import download_member
from hafiza.progress import tqdm


@dataclass(frozen=True)
class Item:
    url: str
    member: zipfile.ZipInfo
    target: Path


def download_items(items: Sequence[Item], title: str, workers: int = 6) -> None:
    """Download the missing files. Files that are already there are skipped."""
    done = [item for item in items if item.target.is_file()]
    waiting = [item for item in items if not item.target.is_file()]
    lock = Lock()
    with tqdm(
        total=sum(item.member.compress_size for item in items),
        initial=sum(item.member.compress_size for item in done),
        desc=title,
        unit="B",
        unit_scale=True,
    ) as bar:

        def report(count: int) -> None:
            with lock:
                bar.update(count)

        finished = len(done)
        bar.set_postfix_str(f"{finished}/{len(items)} files")
        with ThreadPoolExecutor(workers) as pool:
            jobs = [
                pool.submit(download_member, item.url, item.member, item.target, report)
                for item in waiting
            ]
            try:
                for job in as_completed(jobs):
                    job.result()
                    finished += 1
                    bar.set_postfix_str(f"{finished}/{len(items)} files")
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
