# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import newton.viewer

import examples


def test_viser_browser_uses_native_switch_and_reset():
    viewer = Mock(spec=newton.viewer.ViewerViser)
    browser = examples._ExampleBrowser(viewer)
    viewer.register_ui_callback.assert_not_called()
    tree, switch = viewer._configure_example_browser.call_args.args
    path = dict(tree["multiphysics"])["tabechef_kitchen"]
    switch(path)
    assert browser.switch_target == path
    viewer.set_reset_callback.call_args.args[0]()
    assert browser._reset_requested
