"""Download the RelBench multi-table databases and tasks used in the thesis
experiments, and print the table sizes. Cache: ~/.cache/relbench."""
import time
from relbench.datasets import get_dataset
from relbench.tasks import get_task

JOBS = [("rel-event", "user-attendance"), ("rel-trial", "site-success"), ("rel-hm", "item-sales")]
for ds_name, task_name in JOBS:
    t0 = time.time()
    ds = get_dataset(ds_name, download=True)
    db = ds.get_db()
    print(f"== {ds_name}: val_ts={ds.val_timestamp} test_ts={ds.test_timestamp} ({time.time()-t0:.0f}s)", flush=True)
    for name, t in db.table_dict.items():
        print(f"   {name}: rows={len(t.df)} cols={len(t.df.columns)} pkey={t.pkey_col} "
              f"fkeys={t.fkey_col_to_pkey_table} time={t.time_col}", flush=True)
    task = get_task(ds_name, task_name, download=True)
    for split in ("train", "val", "test"):
        tab = task.get_table(split, mask_input_cols=False)
        print(f"   task {task_name} {split}: rows={len(tab.df)} cols={list(tab.df.columns)}", flush=True)
