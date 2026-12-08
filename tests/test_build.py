from mpas_profile import build


def test_unpatched_stamp_keeps_its_old_form(tmp_path):
    (tmp_path / build.STAMP).write_text("abc123\n")      # what earlier versions wrote
    assert build.is_built(tmp_path, "abc123")
    assert not build.is_built(tmp_path, "def456")


def test_changed_patch_is_not_the_same_build(tmp_path):
    patch = tmp_path / "p.patch"
    patch.write_text("one\n")
    (tmp_path / build.STAMP).write_text(build.stamp_text("abc", [patch]))
    assert build.is_built(tmp_path, "abc", [patch])
    assert not build.is_built(tmp_path, "abc")             # built with a patch, asked without
    patch.write_text("two\n")
    assert not build.is_built(tmp_path, "abc", [patch])    # the patch changed: rebuild


def test_fflags_are_part_of_the_build(tmp_path):
    (tmp_path / build.STAMP).write_text(build.stamp_text("abc", fflags="-march=znver4"))
    assert build.is_built(tmp_path, "abc", fflags="-march=znver4")
    assert not build.is_built(tmp_path, "abc")                          # built with flags, asked without
    assert not build.is_built(tmp_path, "abc", fflags="-march=core-avx2")
    assert build.stamp_text("abc") == "abc\n"                           # plain builds keep the old form
