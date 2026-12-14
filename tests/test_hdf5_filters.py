import h5py

import ezmsg.nwb  # noqa: F401


def test_jpeg_ls_filter_registered():
    # FCIDECOMP (JPEG-LS), which Orion uses for compressed NWB recordings.
    assert h5py.h5z.filter_avail(32018)
