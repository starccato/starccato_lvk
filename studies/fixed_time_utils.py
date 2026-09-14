from numpyro.handlers import block, substitute


def fix_time(base, time):
    """Condition on time without including its prior density in the evidence."""
    def model():
        with block(hide=['t_c']), substitute(data={'t_c': time}):
            base()
    return model
