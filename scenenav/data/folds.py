"""Кросс-валидация по тайлам: 4 фолда, в каждом в тесте по 2 тайла, остальные 6 — обучение.

Пары подобраны так, чтобы в тесте каждого фолда каждый класс занимал не менее ~5% пикселей
(по таблице долей классов Dubai); крупные тайлы (7, 8) разведены по разным фолдам.
Валидационного тайла нет: обучение идёт фиксированное число эпох с затуханием скорости,
результат берётся с ПОСЛЕДНЕЙ эпохи, поэтому нет выбора эпохи по тестовым/валидационным данным.
"""
FOLD_TEST_TILES = {
    0: ["Tile_5", "Tile_7"],
    1: ["Tile_3", "Tile_8"],
    2: ["Tile_4", "Tile_6"],
    3: ["Tile_1", "Tile_2"],
}


def fold_split(fold: int, all_tiles):
    """-> (train_tiles, val_tiles, test_tiles); val пустой."""
    if fold not in FOLD_TEST_TILES:
        raise ValueError(f"fold должен быть одним из {sorted(FOLD_TEST_TILES)}")
    test = FOLD_TEST_TILES[fold]
    missing = [t for t in test if t not in all_tiles]
    if missing:
        raise ValueError(f"В датасете нет тайлов {missing}; есть {sorted(all_tiles)}")
    return [t for t in sorted(all_tiles) if t not in test], [], list(test)
