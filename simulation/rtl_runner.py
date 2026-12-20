"""Build Icarus simulation, stream pixel fixtures and parse actual RTL results."""
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from ml.data import ROOT, TILE
from ml.fixed import CHANNELS, MODEL, load_model, write_rom

CLOCK_HZ = 100_000_000  # tb_batch 10 ns clock
CYCLES_PER_TILE = TILE**2 + 1 + CHANNELS * ((TILE-2)**2 * 10 + 2)
NAMES = {2: "ACCEPT", 3: "REVIEW", 4: "REJECT", 5: "FAULT"}
RTL = [ROOT / "rtl" / file for file in ("arithmetic.sv", "tiny_cnn.sv",
                                       "quality_controller.sv", "steelvision_top.sv")]


def tool(name):
    suffix = ".exe" if os.name == "nt" else ""
    relative_bins = (".tools/oss-cad-suite/bin", ".tools/icarus/bin")
    for folder in relative_bins:
        candidate = ROOT / folder / (name + suffix)
        if candidate.is_file():
            return str(candidate)
    return shutil.which(name)


def run(command, cwd=ROOT, timeout=90):
    env = os.environ.copy()
    binary_dir = Path(command[0]).parent
    paths = [str(binary_dir)]
    if binary_dir.parent.name == "oss-cad-suite":
        paths.append(str(binary_dir.parent / "lib"))
    env["PATH"] = os.pathsep.join([*paths, env.get("PATH", "")])
    try:
        result = subprocess.run([str(x) for x in command], cwd=cwd, env=env, text=True,
                                capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{Path(command[0]).name} exceeded {timeout} seconds.") from exc
    if result.returncode:
        raise RuntimeError(f"{Path(command[0]).name} exited {result.returncode}\n"
                           f"{result.stdout}{result.stderr}")
    return result.stdout + result.stderr


@dataclass
class Batch:
    scores: np.ndarray
    cycles: np.ndarray
    decisions: list[str]
    features: np.ndarray
    pooled: np.ndarray
    wall_seconds: float
    log: str


class Simulator:
    def __init__(self):
        self.compiler, self.runtime = tool("iverilog"), tool("vvp")
        if not (self.compiler and self.runtime):
            raise RuntimeError("Icarus Verilog is missing. Run scripts/setup.ps1 or put iverilog and vvp on PATH.")

    def compile(self, bench, folder):
        target = folder / f"{bench}.vvp"
        run([self.compiler, "-g2012", "-Wall", "-s", bench, "-o", target,
             *RTL, ROOT / "verification" / f"{bench}.sv"])
        return target

    def units(self):
        with TemporaryDirectory(prefix="sv-units-") as folder:
            work = Path(folder)
            log = run([self.runtime, self.compile("tb_units", work)], cwd=work)
            if "UNIT PASS" not in log:
                raise RuntimeError(log)
            return log

    def batch(self, signed_tiles, limits, *, model=None, trace=False, stalls=0, wave=None, protocol=False):
        signed_tiles = np.asarray(signed_tiles)
        if (signed_tiles.ndim != 3 or signed_tiles.shape[1:] != (TILE, TILE) or
                signed_tiles.dtype != np.int8 or len(signed_tiles) == 0):
            raise ValueError("RTL requires a nonempty N×16×16 array of signed INT8 tiles.")
        low, high = limits
        if not -(2**31) <= low < high < 2**31 or stalls < 0:
            raise ValueError("Invalid hardware thresholds or input stall count.")
        start = time.perf_counter()
        with TemporaryDirectory(prefix="sv-rtl-") as folder:
            work = Path(folder)
            rom = work / "models" / "params.hex"
            rom.parent.mkdir()
            if model is None:
                shutil.copyfile(MODEL.with_name("params.hex"), rom)
            else:
                write_rom(model, rom)
            vector_file = work / "input.txt"
            with vector_file.open("w", encoding="ascii") as output:
                output.write(f"{len(signed_tiles)} {low} {high} {stalls}\n")
                np.savetxt(output, signed_tiles.reshape(-1, TILE), fmt="%d")
            args = [self.runtime, self.compile("tb_batch", work), "+input=input.txt"]
            if trace:
                args.append("+trace")
            if wave:
                args.append("+wave")
            if protocol:
                args.append("+protocol")
            log = run(args, cwd=work)
            if wave:
                shutil.copyfile(work / "inspection.vcd", wave)

        lines = log.splitlines()
        rows = [tuple(map(int, line.split()[1:])) for line in lines if line.startswith("RESULT ")]
        if len(rows) != len(signed_tiles) or f"BATCH PASS {len(signed_tiles)}" not in lines:
            raise RuntimeError("Incomplete RTL output\n" + log[-2000:])
        scores, cycles, decisions = np.array(rows).T
        features = np.array([int(line.split()[1]) for line in lines if line.startswith("FEATURE ")])
        pools = np.array([list(map(int, line.split()[1:])) for line in lines if line.startswith("POOL ")])
        return Batch(scores, cycles, [NAMES[x] for x in decisions], features, pools,
                     time.perf_counter()-start, log)


if __name__ == "__main__":
    from ml.data import DATA, tiles
    from ml.fixed import quantize_pixels
    images = np.load(DATA)["test_images"][:1]
    result = Simulator().batch(quantize_pixels(tiles(images)), (-10, 10), model=load_model())
    print(result.log)
