"""Static FEA report: HTML generation helpers and the no-model error path.
(Full-site generation is exercised against a real queue by hand; it needs a real MuJoCo model.)"""
import pytest

from arm_design import fea_report


def test_table_formats_rows_and_marks_numeric():
    html = fea_report._table(['Name', 'Value'], [[('l5', ''), ('-822', 'static')]], num_cols=('Value',))
    assert '<th class="num">Value</th>' in html
    assert '<td class="static num">-822</td>' in html and 'l5' in html


def test_instructions_html_is_linkage_aware():
    meta = {'interfaces': [
        {'label': 'l5 <- rs00', 'part': 'l5', 'kind': 'mate'},
        {'label': 'l5 <- l6', 'part': 'l5', 'kind': 'mate', 'role': 'bearing'},
        {'label': 'l5 <- lever_to_l5', 'part': 'l5', 'kind': 'mate', 'role': 'motor'}]}
    html = fea_report._instructions_html(meta, 'l5')
    assert 'FIX' in html and 'rs00' in html
    assert 'APPLY' in html and 'l6' in html and 'lever_to_l5' in html
    assert 'swivel-bearing' in html and 'crank/motor' in html


def test_classic_three_transform_exposes_global():
    """The offline report rewrites the vendored ES modules into classic window.THREE scripts
    (file:// blocks ES-module import). Guards against a silent break on a three.js bump."""
    vendor = fea_report.ASSETS/'vendor'
    three = fea_report._three_global((vendor/'three.module.js').read_text())
    assert 'export{' not in three and 'window.THREE={' in three
    assert 'Scene:' in three and 'OrbitControls' not in three  # OrbitControls is attached separately
    orbit = fea_report._orbit_global((vendor/'OrbitControls.js').read_text())
    assert "from './three.module.js'" not in orbit and 'export { OrbitControls }' not in orbit
    assert '= window.THREE;' in orbit and 'window.THREE.OrbitControls = OrbitControls' in orbit


def test_generate_without_model_raises(tmp_path):
    queue = tmp_path/'queue-empty'
    queue.mkdir()
    (queue/'summary.json').write_text('{"rows": [], "spreads": {}, "problems": [], "tests": []}')
    with pytest.raises((ValueError, OSError)):
        fea_report.generate(queue, tmp_path/'site')
