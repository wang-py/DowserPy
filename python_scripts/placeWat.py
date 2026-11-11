import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

log_lock = threading.Lock()


def reformat_pdb(input_pdb, log=None):
    # log: open file that receives reform's messages; None prints them
    print(f"reformatting {input_pdb} into Dowser format...")
    os.makedirs("temp/", exist_ok=True)
    output = "temp/" + str(Path(input_pdb).stem) + "_DOWSER.pdb"
    # the binaries run from bin/dowser/, so pass absolute paths
    args = ["./reform", "-pdbin", str(Path(input_pdb).resolve()), "-pdbout",
            str(Path(output).resolve())]
    subprocess.run(args, cwd="bin/dowser/", stdout=log, stderr=log, check=True)
    print(f"reformatted pdb saved to {output}")
    return output


def run_placeWat_chunk(protein_dowser, grid_lines, chunk_pdb, log=None,
                       progress=None):
    # placeWat scores every grid point independently of the others, so the
    # grid can be split into chunks that are scored in parallel
    with open(chunk_pdb, 'w') as f:
        f.writelines(grid_lines)
    args = ["./placeWat", protein_dowser, str(Path(chunk_pdb).resolve()),
            "rotate"]
    # stdout is the scored pdb; it goes to a file so that it cannot fill a
    # pipe while stderr is read. stderr prints about one dot per scored grid
    # point, which drives the progress bar; minimization warnings add a few
    # extra dots, so the count is capped at the chunk size
    chunk_output = chunk_pdb + ".out"
    messages = []
    done = 0
    with open(chunk_output, 'w') as f:
        proc = subprocess.Popen(args, cwd="bin/dowser/", stdout=f,
                                stderr=subprocess.PIPE)
        while (data := proc.stderr.read1(4096)):
            messages.append(data)
            if progress is not None:
                step = min(data.count(b'.'), len(grid_lines) - done)
                progress.update(step)
                done += step
        proc.stderr.close()
        if proc.wait() != 0:
            raise subprocess.CalledProcessError(proc.returncode, args)
    if progress is not None:
        progress.update(len(grid_lines) - done)
    # chunks run in threads, so their messages are written one at a time
    with log_lock:
        (log or sys.stderr).write(b"".join(messages).decode())
    with open(chunk_output, 'r') as f:
        return f.read()


def run_placeWat(input_grid_pdb, input_protein_pdb, n_jobs=None):
    os.makedirs("results/", exist_ok=True)
    output = "results/" + str(Path(input_grid_pdb).stem) +\
             "_dowser_energies.pdb"
    # reform and placeWat messages go to the log instead of the terminal
    log_file = "results/" + str(Path(input_grid_pdb).stem) + "_placeWat.log"
    n_jobs = n_jobs or os.cpu_count()
    with open(input_grid_pdb, 'r') as f:
        grid = f.readlines()
    chunk_size = max(1, -(-len(grid) // n_jobs))    # ceiling division
    chunks = [grid[i:i + chunk_size] for i in range(0, len(grid), chunk_size)]

    # threads are enough: the work happens in the placeWat subprocesses
    with open(log_file, 'w') as log, \
            tempfile.TemporaryDirectory(dir="temp/") as tmp, \
            ThreadPoolExecutor(max_workers=n_jobs) as pool:
        input_protein_dowser = reformat_pdb(input_protein_pdb, log)
        print(f"evaluating energies of grid points in {input_grid_pdb} " +
              f"with {n_jobs} placeWat processes, log saved to {log_file}...")
        protein_dowser = str(Path(input_protein_dowser).resolve())
        with tqdm(total=len(grid), unit="water") as progress:
            results = pool.map(
                    run_placeWat_chunk,
                    [protein_dowser] * len(chunks),
                    chunks,
                    [os.path.join(tmp, f"chunk_{i}.pdb") for i in range(len(chunks))],
                    [log] * len(chunks),
                    [progress] * len(chunks))
            # map returns results in chunk order, so the output keeps grid order
            with open(output, 'w') as f:
                f.writelines(results)

    print(f"dowser energies of {input_grid_pdb} are saved to {output}")

    return output
