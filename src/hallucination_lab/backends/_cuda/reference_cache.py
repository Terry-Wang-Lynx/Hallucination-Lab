"""Reuse deterministic reference conformers for the pinned native AF3 runtime."""

from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from threading import RLock, get_ident

from ...provenance import sha256_file

_PATCH_LOCK = RLock()
_RDKIT_HELPER_SHA = "37fd8e8a16b0d7a389438bd950fc3eecb2b17caea1de52b4db67d6332a867030"
_FEATURES_SHA = "fd3eee1bcd93ec184b787479c877b45c8d2adaf000ea2baf3200d3478700dc30"


class ReferenceCache:
    """Cache copies of coordinates before AF3's per-input augmentation."""

    def __init__(self, module, chem):
        self._module = module
        self._original = module.get_random_conformer
        self._chem = chem
        self._flags = chem.PropertyPickleOptions.AllProps | chem.PropertyPickleOptions.CoordsAsDouble
        self._entries = OrderedDict()

    @classmethod
    def from_runtime(cls):
        from alphafold3.data.tools import rdkit_utils
        from alphafold3.model import features
        from rdkit import Chem

        with _PATCH_LOCK:
            fn = getattr(rdkit_utils.get_random_conformer, "__code__", None)
            if (fn is None or Path(fn.co_filename).resolve() != Path(rdkit_utils.__file__).resolve()
                    or sha256_file(rdkit_utils.__file__) != _RDKIT_HELPER_SHA
                    or sha256_file(features.__file__) != _FEATURES_SHA
                    or rdkit_utils.get_random_conformer.__module__ != rdkit_utils.__name__):
                return None
            return cls(rdkit_utils, Chem)

    def _conformer(self, mol, random_seed, max_iterations, logging_name):
        if not isinstance(random_seed, int) or random_seed < 0:
            return self._original(mol, random_seed, max_iterations, logging_name)
        key = (mol.ToBinary(self._flags), random_seed, max_iterations, logging_name)
        if key in self._entries:
            self._entries.move_to_end(key)
            xyz = self._entries[key]
            conformer = self._chem.Conformer(len(xyz))
            for atom, point in enumerate(xyz):
                conformer.SetAtomPosition(atom, tuple(point))
            return conformer
        conformer = self._original(mol, random_seed, max_iterations, logging_name)
        if conformer is not None:
            self._entries[key] = conformer.GetPositions()
            if len(self._entries) > 1024:
                self._entries.popitem(last=False)
        return conformer

    @contextmanager
    def use(self):
        with _PATCH_LOCK:
            if self._module.get_random_conformer is not self._original:
                yield
                return
            owner = get_ident()

            def conformer(mol, random_seed, max_iterations, logging_name):
                get = self._conformer if get_ident() == owner else self._original
                return get(mol, random_seed, max_iterations, logging_name)

            self._module.get_random_conformer = conformer
            try:
                yield
            finally:
                if self._module.get_random_conformer is conformer:
                    self._module.get_random_conformer = self._original

    def clear(self):
        self._entries.clear()
