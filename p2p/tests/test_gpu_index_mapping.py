#!/usr/bin/env python3
"""
Tests for GPU index decoupling: local CUDA ordinal vs physical GPU identity.

Verifies that Endpoint correctly distinguishes between the process-local CUDA
device index and the system-wide physical GPU ordinal, even when
CUDA_VISIBLE_DEVICES restricts or reorders visibility.

Run:  python test_gpu_index_mapping.py          (needs >= 2 GPUs)
"""

import multiprocessing
import os
import struct
import subprocess
import sys
import time

import torch

try:
    from uccl import p2p

    print("✓ Successfully imported p2p")
except ImportError as e:
    print(f"✗ Failed to import p2p: {e}")
    sys.exit(1)


NUM_GPUS = torch.cuda.device_count()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _skip(reason: str):
    print(f"SKIP: {reason}")
    return True


def _parse_metadata_gpu_idx(metadata: bytes) -> int:
    """Extract the gpu_idx field from Endpoint metadata."""
    _, _, gpu_idx = p2p.Endpoint.parse_metadata(metadata)
    return gpu_idx


def _run_in_subprocess(
    func_name: str, env_override: dict = None, timeout: int = 30
) -> subprocess.CompletedProcess:
    """Run a test helper function in an isolated subprocess with custom env."""
    env = os.environ.copy()
    if env_override:
        env.update(env_override)
    cmd = [sys.executable, __file__, func_name]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)


# ---------------------------------------------------------------------------
# Test 1: Metadata contains physical GPU index, not local CUDA ordinal
# ---------------------------------------------------------------------------


def test_metadata_physical_gpu_idx():
    """Endpoint.get_metadata() should embed the physical GPU index."""
    if NUM_GPUS < 1:
        return _skip("No GPU available")

    print("Running test_metadata_physical_gpu_idx...")

    ep = p2p.Endpoint(local_gpu_idx=0)
    metadata = ep.get_metadata()
    gpu_idx = _parse_metadata_gpu_idx(metadata)

    # With all GPUs visible, local 0 should map to physical 0.
    assert gpu_idx == 0, f"Expected physical gpu_idx=0, got {gpu_idx}"
    print(f"  metadata gpu_idx = {gpu_idx} (physical) ✓")

    if NUM_GPUS >= 2:
        ep2 = p2p.Endpoint(local_gpu_idx=1)
        gpu_idx2 = _parse_metadata_gpu_idx(ep2.get_metadata())
        assert gpu_idx2 == 1, f"Expected physical gpu_idx=1, got {gpu_idx2}"
        print(f"  metadata gpu_idx = {gpu_idx2} (physical, GPU 1) ✓")

    print("✓ test_metadata_physical_gpu_idx passed")
    return True


# ---------------------------------------------------------------------------
# Test 2: Constructor auto-detects physical index under CUDA_VISIBLE_DEVICES
# ---------------------------------------------------------------------------


# This helper runs in a subprocess with CUDA_VISIBLE_DEVICES set.
def _subprocess_constructor_physical_idx():
    """Subprocess entry: Endpoint(physical_idx) should resolve to local 0."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    physical_idx = int(os.environ["TEST_PHYSICAL_IDX"])

    ep = p2p.Endpoint(physical_idx)
    metadata = ep.get_metadata()
    gpu_idx = _parse_metadata_gpu_idx(metadata)

    # The metadata should contain the physical GPU index we passed.
    assert gpu_idx == physical_idx, (
        f"CUDA_VISIBLE_DEVICES={cvd}: "
        f"expected metadata gpu_idx={physical_idx}, got {gpu_idx}"
    )
    print(
        f"OK: CUDA_VISIBLE_DEVICES={cvd}, Endpoint({physical_idx}) → "
        f"metadata gpu_idx={gpu_idx}"
    )


def test_constructor_physical_idx():
    """Endpoint(physical_idx) should work when physical_idx >= visible count."""
    if NUM_GPUS < 2:
        return _skip("Need >= 2 GPUs")

    print("Running test_constructor_physical_idx...")

    # GPU 0 visible, pass physical index 0 → should work (local 0 == phys 0)
    r = _run_in_subprocess(
        "_subprocess_constructor_physical_idx",
        {"CUDA_VISIBLE_DEVICES": "0", "TEST_PHYSICAL_IDX": "0"},
    )
    assert (
        r.returncode == 0
    ), f"Failed for GPU 0:\nstdout: {r.stdout}\nstderr: {r.stderr}"
    print("  CUDA_VISIBLE_DEVICES=0, Endpoint(0) ✓")

    # GPU 1 visible, pass physical index 1 → should auto-detect (1 >= ngpus=1)
    r = _run_in_subprocess(
        "_subprocess_constructor_physical_idx",
        {"CUDA_VISIBLE_DEVICES": "1", "TEST_PHYSICAL_IDX": "1"},
    )
    assert (
        r.returncode == 0
    ), f"Failed for GPU 1:\nstdout: {r.stdout}\nstderr: {r.stderr}"
    print("  CUDA_VISIBLE_DEVICES=1, Endpoint(1) ✓")

    if NUM_GPUS >= 4:
        # GPU 3 visible, pass physical index 3
        r = _run_in_subprocess(
            "_subprocess_constructor_physical_idx",
            {"CUDA_VISIBLE_DEVICES": "3", "TEST_PHYSICAL_IDX": "3"},
        )
        assert (
            r.returncode == 0
        ), f"Failed for GPU 3:\nstdout: {r.stdout}\nstderr: {r.stderr}"
        print("  CUDA_VISIBLE_DEVICES=3, Endpoint(3) ✓")

    print("✓ test_constructor_physical_idx passed")
    return True


# ---------------------------------------------------------------------------
# Test 3: Constructor with local index 0 under restricted visibility
# ---------------------------------------------------------------------------


def _subprocess_constructor_local_idx():
    """Subprocess entry: Endpoint(0) should use local 0 and resolve physical."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    expected_physical = int(os.environ["TEST_EXPECTED_PHYSICAL"])

    ep = p2p.Endpoint(0)
    metadata = ep.get_metadata()
    gpu_idx = _parse_metadata_gpu_idx(metadata)

    assert gpu_idx == expected_physical, (
        f"CUDA_VISIBLE_DEVICES={cvd}: "
        f"Endpoint(0) metadata gpu_idx={gpu_idx}, expected physical={expected_physical}"
    )
    print(
        f"OK: CUDA_VISIBLE_DEVICES={cvd}, Endpoint(0) → "
        f"metadata gpu_idx={gpu_idx} (physical)"
    )


def test_constructor_local_idx():
    """Endpoint(0) should resolve physical correctly under CUDA_VISIBLE_DEVICES."""
    if NUM_GPUS < 2:
        return _skip("Need >= 2 GPUs")

    print("Running test_constructor_local_idx...")

    # Only GPU 1 visible → Endpoint(0) means local 0, which is physical 1
    r = _run_in_subprocess(
        "_subprocess_constructor_local_idx",
        {"CUDA_VISIBLE_DEVICES": "1", "TEST_EXPECTED_PHYSICAL": "1"},
    )
    assert r.returncode == 0, f"Failed:\nstdout: {r.stdout}\nstderr: {r.stderr}"
    print("  CUDA_VISIBLE_DEVICES=1, Endpoint(0) → physical 1 ✓")

    if NUM_GPUS >= 4:
        # Only GPU 3 visible → Endpoint(0) means local 0, which is physical 3
        r = _run_in_subprocess(
            "_subprocess_constructor_local_idx",
            {"CUDA_VISIBLE_DEVICES": "3", "TEST_EXPECTED_PHYSICAL": "3"},
        )
        assert r.returncode == 0, f"Failed:\nstdout: {r.stdout}\nstderr: {r.stderr}"
        print("  CUDA_VISIBLE_DEVICES=3, Endpoint(0) → physical 3 ✓")

        # GPUs 2,3 visible → Endpoint(0) means local 0, which is physical 2
        r = _run_in_subprocess(
            "_subprocess_constructor_local_idx",
            {"CUDA_VISIBLE_DEVICES": "2,3", "TEST_EXPECTED_PHYSICAL": "2"},
        )
        assert r.returncode == 0, f"Failed:\nstdout: {r.stdout}\nstderr: {r.stderr}"
        print("  CUDA_VISIBLE_DEVICES=2,3, Endpoint(0) → physical 2 ✓")

    print("✓ test_constructor_local_idx passed")
    return True


# ---------------------------------------------------------------------------
# Test 4: Two restricted-visibility processes communicate via RDMA fallback
# ---------------------------------------------------------------------------


def _subprocess_server():
    """Subprocess entry: server that accepts and receives data."""
    from uccl import p2p as _p2p
    import torch as _torch

    physical_idx = int(os.environ["TEST_PHYSICAL_IDX"])
    meta_file = os.environ["TEST_META_FILE"]

    ep = _p2p.Endpoint(physical_idx)
    metadata = ep.get_metadata()

    # Write metadata to temp file for client to read
    with open(meta_file, "wb") as f:
        f.write(bytes(metadata))

    # Block until client connects (matches test_engine_metadata.py pattern)
    success, remote_ip, remote_gpu_idx, conn_id = ep.accept()
    assert success, "Server accept failed"

    tensor = _torch.zeros(1024, dtype=_torch.float32, device="cuda:0")
    success, mr_id = ep.reg(tensor.data_ptr(), tensor.numel() * 4)
    assert success, "Server reg failed"

    success = ep.recv(conn_id, mr_id, tensor.data_ptr(), size=tensor.numel() * 4)
    assert success, "Server recv failed"

    expected = _torch.ones(1024, dtype=_torch.float32, device="cuda:0")
    assert tensor.allclose(
        expected
    ), f"Data mismatch! got sum={tensor.sum().item()}, expected 1024.0"
    print("OK: Server received correct data via RDMA fallback")


def _subprocess_client():
    """Subprocess entry: client that connects and sends data."""
    from uccl import p2p as _p2p
    import torch as _torch

    physical_idx = int(os.environ["TEST_PHYSICAL_IDX"])
    meta_file = os.environ["TEST_META_FILE"]

    # Wait for metadata file to appear
    for _ in range(50):
        if os.path.exists(meta_file) and os.path.getsize(meta_file) > 0:
            break
        time.sleep(0.1)

    with open(meta_file, "rb") as f:
        metadata = f.read()
    ip, port, remote_gpu_idx = _p2p.Endpoint.parse_metadata(metadata)

    ep = _p2p.Endpoint(physical_idx)

    success, conn_id = ep.connect(
        remote_ip_addr=ip, remote_gpu_idx=remote_gpu_idx, remote_port=port
    )
    assert success, f"Client connect failed to {ip}:{port}"

    tensor = _torch.ones(1024, dtype=_torch.float32, device="cuda:0")
    success, mr_id = ep.reg(tensor.data_ptr(), tensor.numel() * 4)
    assert success, "Client reg failed"

    success = ep.send(conn_id, mr_id, tensor.data_ptr(), tensor.numel() * 4)
    assert success, "Client send failed"
    print("OK: Client sent data via RDMA fallback")


def test_cross_process_rdma_fallback():
    """Two processes with disjoint CUDA_VISIBLE_DEVICES should communicate via RDMA."""
    if NUM_GPUS < 2:
        return _skip("Need >= 2 GPUs")

    print("Running test_cross_process_rdma_fallback...")

    import tempfile

    meta_file = tempfile.mktemp(prefix="uccl_test_meta_")

    try:
        server_env = os.environ.copy()
        server_env["CUDA_VISIBLE_DEVICES"] = "0"
        server_env["TEST_PHYSICAL_IDX"] = "0"
        server_env["TEST_META_FILE"] = meta_file

        server = subprocess.Popen(
            [sys.executable, __file__, "_subprocess_server"],
            env=server_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        time.sleep(5)  # let server initialize and write metadata

        client_env = os.environ.copy()
        client_env["CUDA_VISIBLE_DEVICES"] = "1"
        client_env["TEST_PHYSICAL_IDX"] = "1"
        client_env["TEST_META_FILE"] = meta_file

        client = subprocess.Popen(
            [sys.executable, __file__, "_subprocess_client"],
            env=client_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        client_out, client_err = client.communicate(timeout=60)
        server_out, server_err = server.communicate(timeout=60)

        if server.returncode != 0:
            raise AssertionError(
                f"Server failed (rc={server.returncode}):\n"
                f"stdout: {server_out.decode()}\nstderr: {server_err.decode()}"
            )
        if client.returncode != 0:
            raise AssertionError(
                f"Client failed (rc={client.returncode}):\n"
                f"stdout: {client_out.decode()}\nstderr: {client_err.decode()}"
            )
    except subprocess.TimeoutExpired:
        server.kill()
        client.kill()
        server.communicate()
        client.communicate()
        raise AssertionError("Timed out waiting for subprocesses")
    finally:
        if os.path.exists(meta_file):
            os.unlink(meta_file)

    print("  Server & client exchanged data with disjoint CUDA_VISIBLE_DEVICES ✓")
    print("✓ test_cross_process_rdma_fallback passed")
    return True


# ---------------------------------------------------------------------------
# Test 5: Metadata uniqueness — different physical GPUs produce different metadata
# ---------------------------------------------------------------------------


def test_metadata_uniqueness():
    """Endpoints on different GPUs should have different gpu_idx in metadata."""
    if NUM_GPUS < 2:
        return _skip("Need >= 2 GPUs")

    print("Running test_metadata_uniqueness...")

    gpu_indices = set()
    for i in range(min(NUM_GPUS, 4)):
        ep = p2p.Endpoint(local_gpu_idx=i)
        gpu_idx = _parse_metadata_gpu_idx(ep.get_metadata())
        assert gpu_idx == i, f"GPU {i}: expected physical {i}, got {gpu_idx}"
        gpu_indices.add(gpu_idx)

    assert len(gpu_indices) == min(
        NUM_GPUS, 4
    ), f"Expected {min(NUM_GPUS, 4)} unique gpu_idx values, got {len(gpu_indices)}: {gpu_indices}"
    print(
        f"  {len(gpu_indices)} endpoints with unique physical gpu_idx: {sorted(gpu_indices)} ✓"
    )
    print("✓ test_metadata_uniqueness passed")
    return True


# ---------------------------------------------------------------------------
# Test 6: parse_metadata round-trip
# ---------------------------------------------------------------------------


def test_parse_metadata_roundtrip():
    """parse_metadata should return the physical gpu_idx embedded by get_metadata."""
    if NUM_GPUS < 1:
        return _skip("No GPU available")

    print("Running test_parse_metadata_roundtrip...")

    ep = p2p.Endpoint(local_gpu_idx=0)
    metadata = ep.get_metadata()
    ip, port, gpu_idx = p2p.Endpoint.parse_metadata(metadata)

    assert isinstance(ip, str) and len(ip) > 0, f"Bad IP: {ip}"
    assert isinstance(port, int) and port > 0, f"Bad port: {port}"
    assert gpu_idx == 0, f"Expected gpu_idx=0, got {gpu_idx}"
    print(f"  parse_metadata → ip={ip}, port={port}, gpu_idx={gpu_idx} ✓")
    print("✓ test_parse_metadata_roundtrip passed")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    print(f"=== GPU Index Mapping Tests (NUM_GPUS={NUM_GPUS}) ===\n")

    tests = [
        test_parse_metadata_roundtrip,
        test_metadata_physical_gpu_idx,
        test_metadata_uniqueness,
        test_constructor_physical_idx,
        test_constructor_local_idx,
        test_cross_process_rdma_fallback,
    ]

    passed = 0
    failed = 0
    skipped = 0
    for test in tests:
        try:
            result = test()
            if result is True:
                passed += 1
            print()
        except Exception as e:
            print(f"✗ {test.__name__} FAILED: {e}\n")
            failed += 1

    total = passed + failed
    print(
        f"=== Results: {passed}/{total} passed"
        f"{f', {failed} failed' if failed else ''} ==="
    )
    sys.exit(1 if failed else 0)


# Subprocess dispatch: when invoked as `python this_file.py <func_name>`
if __name__ == "__main__":
    if len(sys.argv) > 1:
        func = globals().get(sys.argv[1])
        if func and callable(func):
            func(*sys.argv[2:])
        else:
            print(f"Unknown function: {sys.argv[1]}", file=sys.stderr)
            sys.exit(1)
    else:
        main()
