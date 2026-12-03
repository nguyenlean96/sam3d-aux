from sam3d_aux._warnings import KNOWN


def pytest_configure(config):
    for message, category in KNOWN:
        config.addinivalue_line(
            "filterwarnings", f"ignore:.*{message}.*:{category.__name__}"
        )
