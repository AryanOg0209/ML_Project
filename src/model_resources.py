"""Report process memory without additional dependencies."""
import sys


def peak_working_set_bytes():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Memory(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak", "working", "quota_peak_paged", "quota_paged",
                                                     "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile")
            ]
        get_current = ctypes.windll.kernel32.GetCurrentProcess
        get_current.restype = wintypes.HANDLE
        handle = get_current()
        memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Memory), wintypes.DWORD]
        memory_info.restype = wintypes.BOOL
        values = Memory()
        values.size = ctypes.sizeof(values)
        if not memory_info(handle, ctypes.byref(values), values.size):
            raise OSError("Could not read process working-set peak")
        return int(values.peak)
    import resource

    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(maximum if sys.platform == "darwin" else maximum * 1024)
