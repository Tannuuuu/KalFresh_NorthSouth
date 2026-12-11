import config


def test_constants_match_spec():
    assert config.END_OF_LIFE_STAGE == 4
    assert config.STAGE_NAMES == {
        1: "Underripe",
        2: "Breaking",
        3: "Ripe (first stage)",
        4: "Ripe (second stage)",
        5: "Overripe",
    }
    assert config.AMBIENT_ASSUMED_C == 23.0
    assert config.GROUP_TEMP_C == {"T10": 10.0, "T20": 20.0, "Tam": 23.0}
    assert config.T_REF_C == 20.0
    assert config.RECOMMENDED_STORAGE_C == 10.0
    assert (config.TEMP_MIN_C, config.TEMP_MAX_C) == (0.0, 50.0)
    assert (config.VALIDATED_MIN_C, config.VALIDATED_MAX_C) == (10.0, 23.0)
    assert config.HEAT_WARNING_C == 40.0
    assert config.CHILLING_WARNING_C == 10.0
    assert config.EARLY_WARNING_DAYS == 3.0
    assert config.IMAGE_SIZE == 192
    assert config.TEST_RATIO == 0.2
    assert config.RANDOM_SEED == 42
    assert config.N_FOLDS == 5
    assert (config.MASK_MIN_FRAC, config.MASK_MAX_FRAC) == (0.05, 0.90)
    assert (config.OOD_PCT_LOW, config.OOD_PCT_HIGH) == (0.5, 99.5)
    assert config.OOD_MAX_FEATURES_OUT == 5
    assert config.JND_DELTA_E == 2.3
    assert config.MAX_UPLOAD_MEGAPIXELS == 25
    assert config.DEFAULT_TEMPERATURE_C == 20.0


def test_sell_windows_match_spec():
    windows = [(w["group"], w["window"], w["action"]) for w in config.SELL_WINDOWS]
    assert windows == [
        (1, "Unripe", "Normal stock, let it ripen"),
        (2, "Ripening", "Sell before newer stock (FEFO priority)"),
        (3, "Ready/past", "Sell today or use in prepared food; remove if overripe"),
    ]


def test_ripeness_groups():
    assert config.GROUP_NAMES == {1: "Unripe", 2: "Ripening", 3: "Ready/past"}
    assert config.STAGE_TO_GROUP == {1: 1, 2: 2, 3: 2, 4: 3, 5: 3}
