import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from AshareData.dataloader import _NpyPage, _PagedCodeArray, _open_page


def test_lazy_pages_keep_original_indexing_and_survive_eviction(tmp_path):
    full = np.arange(30, dtype=np.float32).reshape(10, 3)
    pages = []
    for k, part in enumerate(np.array_split(full, [4, 8])):
        path = tmp_path / f'{k}.npy'
        np.save(path, part)
        pages.append(_NpyPage(str(path)))
    array = _PagedCodeArray(pages, [2, 0])
    expected = full[:, [2, 0]]
    np.testing.assert_array_equal(np.asarray(array), expected)
    np.testing.assert_array_equal(np.asarray(array[3:9][1:5]), expected[4:8])
    np.testing.assert_array_equal(array[[9, 0, 5, 5]], expected[[9, 0, 5, 5]])
    np.testing.assert_array_equal(array[:, 1], expected[:, 1])
    assert array[-1, 0] == expected[-1, 0]
    retained = pages[0][:]
    _open_page.cache_clear()
    np.testing.assert_array_equal(retained, full[:4])
    np.testing.assert_array_equal(np.asarray(array), expected)


def test_atomic_replacement_does_not_mix_data_generations(tmp_path):
    path, new = tmp_path / 'part.npy', tmp_path / 'replacement.npy'
    np.save(path, np.array([[1, 2]], dtype=np.float32))
    old = _NpyPage(str(path))
    _open_page.cache_clear()
    np.save(new, np.array([[3, 4]], dtype=np.float32))
    os.replace(new, path)
    with pytest.raises(RuntimeError, match='行情数据已更新'):
        old[:]
    np.testing.assert_array_equal(_NpyPage(str(path))[:], [[3, 4]])


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux file descriptor stress test')
def test_more_pages_than_process_file_limit_and_repeated_reads(tmp_path):
    script = r'''
import gc, os, resource, sys
import numpy as np
from AshareData.dataloader import _NpyPage, _PagedCodeArray, _open_page
root = sys.argv[1]
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(512, hard), hard))
baseline = len(os.listdir('/proc/self/fd'))
for i in range(700):
    np.save(f'{root}/{i}.npy', np.full((2, 3), i, dtype=np.float32))
for repeat in range(3):
    array = _PagedCodeArray([_NpyPage(f'{root}/{i}.npy') for i in range(700)], [0, 2])
    result = np.asarray(array)
    np.testing.assert_array_equal(result[:, 0], np.repeat(np.arange(700), 2))
    assert _open_page.cache_info().currsize <= 128
    assert len(os.listdir('/proc/self/fd')) <= baseline + 140
    del array, result
    gc.collect()
_open_page.cache_clear()
gc.collect()
assert len(os.listdir('/proc/self/fd')) <= baseline + 2
print('700 pages / limit 512 / 3 repetitions: passed')
'''
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path)],
                            cwd=Path(__file__).resolve().parents[2],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
