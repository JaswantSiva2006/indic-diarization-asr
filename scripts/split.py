"""Fixed dev/test split of the clips (by hash of the clip id, ~1/3 dev). Writes data/split_dev.txt, data/split_test.txt."""
import hashlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import load_clips  # noqa: E402
clips = [c.clip_id for c in load_clips(sys.argv[1] if len(sys.argv) > 1 else "data/youtube_segments.csv")]
dev = [c for c in clips if int(hashlib.md5(c.encode()).hexdigest(), 16) % 3 == 0]
test = [c for c in clips if c not in dev]
Path("data/split_dev.txt").write_text("\n".join(dev)); Path("data/split_test.txt").write_text("\n".join(test))
print(len(dev), "dev", len(test), "test")
