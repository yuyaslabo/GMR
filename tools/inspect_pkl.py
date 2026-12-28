import pickle
import sys
import numpy as np


def describe(obj, name="root", indent=0, max_items=10):
    """Pythonオブジェクトの構造を再帰的に表示"""

    prefix = " " * indent

    print(f"{prefix}{name}")
    print(f"{prefix}  type = {type(obj)}")

    # dict
    if isinstance(obj, dict):
        print(f"{prefix}  len  = {len(obj)}")
        print(f"{prefix}  keys = {list(obj.keys())}")

        for i, (key, value) in enumerate(obj.items()):
            if i >= max_items:
                print(f"{prefix}  ... ({len(obj) - max_items} more)")
                break

            print()
            describe(value, f"[{repr(key)}]", indent + 4, max_items)

    # list / tuple
    elif isinstance(obj, (list, tuple)):
        print(f"{prefix}  len = {len(obj)}")

        for i, value in enumerate(obj[:max_items]):
            print()
            describe(value, f"[{i}]", indent + 4, max_items)

        if len(obj) > max_items:
            print(f"{prefix}  ... ({len(obj) - max_items} more)")

    # numpy
    elif isinstance(obj, np.ndarray):
        print(f"{prefix}  shape = {obj.shape}")
        print(f"{prefix}  dtype = {obj.dtype}")

        if obj.size > 0:
            flat = obj.reshape(-1)

            sample = flat[:min(10, len(flat))]

            print(f"{prefix}  min = {np.min(obj)}")
            print(f"{prefix}  max = {np.max(obj)}")
            print(f"{prefix}  mean = {np.mean(obj)}")
            print(f"{prefix}  sample = {sample}")

    # scalar
    else:
        print(f"{prefix}  value = {repr(obj)[:500]}")


def inspect_pickle(filename):

    print("=" * 80)
    print("MimicKit PKL Inspector")
    print("=" * 80)

    print()
    print("FILE:")
    print(filename)

    print()
    print("Loading...")

    with open(filename, "rb") as f:
        data = pickle.load(f)

    print("Loaded successfully.")
    print()

    print("=" * 80)
    print("STRUCTURE")
    print("=" * 80)

    describe(data)

    print()
    print("=" * 80)
    print("TOP LEVEL SUMMARY")
    print("=" * 80)

    print("type:", type(data))

    if isinstance(data, dict):

        print("keys:")

        for key in data.keys():

            value = data[key]

            print()
            print(f"  {key!r}")
            print(f"    type : {type(value)}")

            if isinstance(value, np.ndarray):

                print(f"    shape: {value.shape}")
                print(f"    dtype: {value.dtype}")

            elif isinstance(value, (list, tuple)):

                print(f"    len  : {len(value)}")

                if len(value) > 0:
                    print(f"    first type: {type(value[0])}")

            else:

                print(f"    value: {repr(value)[:300]}")

    elif isinstance(data, np.ndarray):

        print("shape:", data.shape)
        print("dtype:", data.dtype)

    elif isinstance(data, (list, tuple)):

        print("length:", len(data))

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":

    if len(sys.argv) < 2:

        print()
        print("Usage:")
        print()
        print("  python inspect_pkl.py your_motion.pkl")
        print()

        sys.exit(1)

    filename = sys.argv[1]

    inspect_pickle(filename)