"""Runs app.py with a fake model (for tests/test_ui.py and local screenshots)."""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from test_app import CFG, RULE, brightness_fn  # noqa: E402

import snpl_app.models as models  # noqa: E402
from snpl_app.scoring import Ensemble  # noqa: E402

models.fetch_model_dir = lambda *a, **k: '/fake'
models.load_rule = lambda d: ({'rule': RULE, 'settings': CFG, 'models': ['f1', 'f2'], 'model_run': 'final_v1',
                                 'safety_factor': 1.3}, d)
models.model_paths = lambda *a, **k: ['f1', 'f2']
Ensemble.from_files = classmethod(lambda cls, paths, cfg: cls([brightness_fn, brightness_fn], cfg))

# A fake Box (tests/fake_box.py) instead of the real one
import fake_box  # noqa: E402
import snpl_app.box as box_mod  # noqa: E402
if not hasattr(box_mod.BoxClient, '_real_init'):
    box_mod.BoxClient._real_init = box_mod.BoxClient.__init__

    def _fake_init(self, client_id, client_secret, session=None, sleep=None):
        box_mod.BoxClient._real_init(self, client_id, client_secret, session=session or fake_box.SHARED,
                                     sleep=lambda s: None)
    box_mod.BoxClient.__init__ = _fake_init

# Optional test switches (the real functions are put back first, because modules stay loaded between tests)
if not hasattr(models, '_real'):
    models._real = {'load_check': models.load_check, 'verify_model': models.verify_model}
models.load_check, models.verify_model = models._real['load_check'], models._real['verify_model']
if os.environ.get('TEST_TRAIN_MD5'):
    models.load_check = lambda d: {'training_md5': os.environ['TEST_TRAIN_MD5'].split(',')}
    models.verify_model = lambda rule_json, paths, check: {'verified': True, 'message': 'checked'}
if os.environ.get('TEST_WRONG_MODEL'):
    def _wrong(rule_json, paths, check):
        raise models.WrongModelError('Only 0 of the 5 model files are the ones notebook 13 checked.')
    models.verify_model = _wrong

runpy.run_path(os.path.join(os.path.dirname(HERE), 'app.py'), run_name='__main__')
