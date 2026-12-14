"""Near-floor contacts must survive the compiled body broad-phase filter."""
import sys
from pathlib import Path
import mujoco
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from screen_cmu90_19_inverse_dynamics import set_query_margin


def check_nearby_multigeom_foot_is_found_after_runtime_margin_change():
    xml='''<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
    <body pos="0 0 .053"><freejoint/>
    <geom type="capsule" fromto="-.1 0 0 .1 0 0" size=".05"/>
    <geom type="sphere" pos="0 0 .2" size=".03"/>
    </body></worldbody></mujoco>'''
    model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model)
    set_query_margin(model,data,.015)
    mujoco.mj_forward(model,data)
    contacts=[c for c in data.contact if 0 in model.geom_bodyid[c.geom]]
    assert contacts and min(c.dist for c in contacts)<.004
    compiled=mujoco.MjModel.from_xml_string(xml.replace('<geom ','<geom margin=".015" '))
    expected=mujoco.MjData(compiled);mujoco.mj_forward(compiled,expected)
    assert len(contacts)==expected.ncon


class ContactMarginTests(unittest.TestCase):
    def test_nearby_multigeom_foot(self):
        check_nearby_multigeom_foot_is_found_after_runtime_margin_change()


if __name__ == "__main__":
    unittest.main()
