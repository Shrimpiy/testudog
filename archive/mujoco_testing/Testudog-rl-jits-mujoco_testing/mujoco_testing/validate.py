"""Validation script for MuJoCo quadruped training environment.

Checks that all required dependencies are importable, the GPU is detected
by JAX, and MuJoCo can initialize successfully. Run this before training
to catch setup issues early.

Usage:
    python validate.py
"""

import sys
import importlib

from dotenv import load_dotenv

load_dotenv()


def check_import(module_name: str, display_name: str | None = None) -> bool:
    """Try to import a module and report success/failure.

    Args:
        module_name: Dotted module path to import.
        display_name: Human-readable name for the report (defaults to module_name).

    Returns:
        True if the import succeeded, False otherwise.
    """
    display_name = display_name or module_name
    try:
        importlib.import_module(module_name)
        print(f"  [OK]   {display_name}")
        return True
    except ImportError as e:
        print(f"  [FAIL] {display_name} -- {e}")
        return False


def validate_imports() -> bool:
    """Validate all required project dependencies can be imported."""
    print("Checking required imports...")
    required_modules = [
        ("numpy", "numpy"),
        ("jax", "jax"),
        ("jax.numpy", "jax.numpy"),
        ("matplotlib", "matplotlib"),
        ("mediapy", "mediapy"),
        ("mujoco", "mujoco"),
        ("mujoco.mjx", "mujoco.mjx (MJX backend)"),
        ("dotenv", "python-dotenv"),
        ("etils.epath", "etils"),
        ("ml_collections", "ml_collections"),
        ("flax", "flax"),
        ("orbax.checkpoint", "orbax-checkpoint"),
        ("brax", "brax"),
        ("brax.envs", "brax.envs"),
        ("brax.training.agents.ppo.train", "brax PPO trainer"),
        ("brax.training.agents.ppo.networks", "brax PPO networks"),
        ("brax.io", "brax.io"),
        ("tqdm", "tqdm"),
    ]

    all_ok = True
    for module_name, display_name in required_modules:
        if not check_import(module_name, display_name):
            all_ok = False

    return all_ok


def validate_gpu() -> bool:
    """Check that JAX can see a GPU device."""
    print("\nChecking GPU availability...")
    import jax

    devices = jax.devices()
    gpu_devices = [d for d in devices if d.platform == "gpu"]

    if gpu_devices:
        print(f"  [OK]   Found {len(gpu_devices)} GPU(s):")
        for d in gpu_devices:
            print(f"         - {d}")
        return True
    else:
        print(f"  [WARN] No GPU detected. Available devices: {devices}")
        print("         Training will be extremely slow on CPU.")
        return False


def validate_mujoco() -> bool:
    """Verify MuJoCo can load a minimal model."""
    print("\nChecking MuJoCo installation...")
    import mujoco

    try:
        mujoco.MjModel.from_xml_string("<mujoco/>")
        print("  [OK]   MuJoCo model creation works")
    except Exception as e:
        print(f"  [FAIL] MuJoCo model creation failed: {e}")
        return False

    return True


def validate_barkour_model() -> bool:
    """Check that the Barkour robot model XML files exist and can be loaded."""
    print("\nChecking Barkour model files...")
    from etils import epath

    model_dir = epath.Path("mujoco_menagerie/google_barkour_vb")
    scene_file = model_dir / "scene_mjx.xml"

    if not scene_file.exists():
        print(f"  [FAIL] Scene file not found: {scene_file}")
        print("         Make sure mujoco_menagerie submodule is initialized.")
        return False
    print(f"  [OK]   Scene file found: {scene_file}")

    try:
        import mujoco

        model = mujoco.MjModel.from_xml_path(scene_file.as_posix())
        print(
            f"  [OK]   Model loaded: {model.nq} qpos, {model.nv} qvel, {model.nu} actuators"
        )
    except Exception as e:
        print(f"  [FAIL] Could not load model: {e}")
        return False

    return True


def validate_environment() -> bool:
    """Register and instantiate the BarkourEnv to verify the full pipeline."""
    print("\nChecking BarkourEnv initialization...")
    try:
        from barkour_env import register_environment, get_environment

        register_environment()
        env = get_environment()
        print(f"  [OK]   BarkourEnv created (dt={env.dt:.4f}s)")
        return True
    except Exception as e:
        print(f"  [FAIL] BarkourEnv initialization failed: {e}")
        return False


def main():
    print("=" * 60)
    print("  MuJoCo Quadruped Training -- Environment Validation")
    print("=" * 60)
    print()

    results = {}
    results["imports"] = validate_imports()
    results["gpu"] = validate_gpu()
    results["mujoco"] = validate_mujoco()
    results["model"] = validate_barkour_model()
    results["environment"] = validate_environment()

    print()
    print("=" * 60)
    print("  Summary")
    print("=" * 60)
    all_passed = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {name:<20s} {status}")
        if not passed and name != "gpu":
            all_passed = False

    print()
    if all_passed:
        if not results["gpu"]:
            print("All checks passed, but no GPU was found.")
            print("Training will work but will be very slow on CPU.")
        else:
            print("All checks passed. Ready to train.")
    else:
        print("Some checks failed. Fix the issues above before training.")
        sys.exit(1)


if __name__ == "__main__":
    main()
