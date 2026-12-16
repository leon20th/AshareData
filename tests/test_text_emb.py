import numpy as np
from AshareData.datautils.dataloaders.feature_build.build_text_emb import (
    Builder, available, code_index, pool,
)
from AshareData.datautils.dataloaders.text_emb import TextEmbeddings, DIM


class Fake:
    def encode(self, texts):
        x = np.eye(2, DIM, dtype='<f2')
        return [np.vstack([x, pool(x)]) if t == 'long' else x[:1] for t in texts]


def test_incremental(tmp_path):
    b = Builder(tmp_path)
    b.encoder = Fake()
    day = available('2026-12-11', True)
    assert day == available('2026-12-14', False) == available('2026-12-12', False)
    code = code_index('000001')
    first = [('ann:1', day, ['000001'], 'long')]
    assert b.build(first) == 1
    r = TextEmbeddings(tmp_path)
    assert r.document('ann', 1, True).shape == (2, DIM)
    assert r.preload(day) == 1
    assert b.build(first) == 0
    b.build([('ann:2', day, ['000001'], 'short'), ('em:1', day, [], 'short')])
    x, n = r.batch([day, day-1, day], code)
    assert list(n) == [2, 0, 2]
    np.testing.assert_array_equal(x[0], pool(np.stack([r.document('ann', i) for i in (1, 2)])))
    assert not x[1].any()
    b.build([('ann:1', day+1, ['000001'], 'short')])
    assert r.batch(day, code)[1] == 1
    assert r.batch(day, code, 'news')[1] == 0
    assert r.document('em', 1) is not None
    r.close()


def test_queue_replay(tmp_path, monkeypatch):
    import gzip
    import sqlite3
    from AshareData.datautils.dataloaders.feature_build import build_text_emb as job

    monkeypatch.setattr(job, 'SINA', tmp_path/'source.db')
    src = sqlite3.connect(job.SINA)
    src.executescript("""
        create table base(id text primary key,day,code);
        create table docs(id text primary key,body,error);
        create table daily_queue(id text primary key);
    """)
    with src:
        for i in range(70):
            src.execute("insert into base values(?,'2026-12-11','000001')", (str(i),))
            src.execute("insert into docs values(?,?,'')", (str(i), gzip.compress(b'long')))
        src.execute('insert into daily_queue select id from docs')
    builder = Builder(tmp_path)
    builder.encoder = Fake()
    job.daily_announcements(builder)
    assert not src.execute('select count(*) from daily_queue').fetchone()[0]
    size = builder.path.stat().st_size
    job.announcements(builder)
    assert builder.path.stat().st_size == size
    assert builder.state('history') == 70
    r = TextEmbeddings(tmp_path)
    assert r.batch(available('2026-12-11', True), code_index('000001'))[1] == 70
    r.close()
