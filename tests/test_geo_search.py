"""Bounds filter for map geo search — no network."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geo_search import (  # noqa: E402
    _catalog_houses,
    _local_street_items,
    filter_kgd,
    format_address_label,
    in_kgd_bounds,
    normalize_street_query,
    search_streets,
    split_street_house,
)


class GeoBoundsTests(unittest.TestCase):
    def test_in_bounds_center(self):
        self.assertTrue(in_kgd_bounds(54.71, 20.51))

    def test_out_of_bounds(self):
        self.assertFalse(in_kgd_bounds(55.75, 37.62))  # Moscow
        self.assertFalse(in_kgd_bounds(54.71, 18.0))

    def test_filter_drops_outside(self):
        items = [
            {"lat": 54.71, "lon": 20.51, "label": "ok"},
            {"lat": 55.75, "lon": 37.62, "label": "msk"},
            {"lat": "bad", "lon": 20.5, "label": "bad"},
        ]
        out = filter_kgd(items)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["label"], "ok")


class SplitAddressTests(unittest.TestCase):
    def test_house_number(self):
        street, house = split_street_house("Ленинский проспект, 30")
        self.assertEqual(house, "30")
        self.assertIn("Ленинский", street)

    def test_house_space(self):
        street, house = split_street_house("пр. Мира 20")
        self.assertEqual(house, "20")
        self.assertTrue(street)

    def test_street_only(self):
        street, house = split_street_house("Ленинский")
        self.assertIsNone(house)
        self.assertEqual(street, "Ленинский")

    def test_abbr_mira(self):
        self.assertIn("проспект", normalize_street_query("пр. Мира, 20").casefold())
        street, house = split_street_house("пр. Мира, 20")
        self.assertEqual(house, "20")
        self.assertIn("проспект", street.casefold())

    def test_catalog_houses_leninsky(self):
        houses = _catalog_houses("Ленинский")
        nums = {h["house_number"] for h in houses}
        self.assertTrue({"10", "15", "30"} & nums)
        self.assertTrue(all("," in (h["label"] or "") for h in houses))

    def test_local_streets_oblast(self):
        hits = _local_street_items("Чувашская", limit=5)
        self.assertTrue(hits)
        self.assertTrue(any("чуваш" in (h.get("label") or "").casefold() for h in hits))
        self.assertTrue(all(in_kgd_bounds(h["lat"], h["lon"]) for h in hits))

    def test_format_ul_house_city(self):
        self.assertEqual(
            format_address_label("улица Фрунзе", "4", "Калининград"),
            "Ул. Фрунзе, 4, Калининград",
        )
        self.assertEqual(
            format_address_label("Ленинский проспект", "30", "Калининград"),
            "Ленинский пр., 30, Калининград",
        )

    def test_search_frunze_house(self):
        hits = search_streets("фрунзе 4", limit=5)
        self.assertTrue(hits)
        self.assertTrue(any(
            h.get("house_number") == "4" and "фрунзе" in (h.get("label") or "").casefold()
            for h in hits
        ))
        self.assertTrue(any(", 4, " in (h.get("label") or "") for h in hits))

    def test_search_frunze_lists_houses(self):
        hits = search_streets("фрунзе", limit=20)
        houses = [h for h in hits if h.get("house_number")]
        self.assertGreaterEqual(len(houses), 5)
        self.assertTrue(all("фрунзе" in (h.get("road") or "").casefold() for h in houses[:5]))

    def test_trigram_typo(self):
        hits = _local_street_items("фрунзк", limit=5)
        self.assertTrue(any("фрунзе" in (h.get("road") or "").casefold() for h in hits))


if __name__ == "__main__":
    unittest.main()
