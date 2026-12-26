"""Deterministic synthetic 5-table Yelp Open Dataset generator.

Generates 100% synthetic NDJSON records matching the Yelp Open Dataset schema,
including nested attributes, late-night hours, nulls, end-of-dataset snapshot
fields that intentionally disagree with point-in-time history, exact-timestamp
ties, two-sided cold start, temporal drift (2020-2021), a holdout metro
(Tampa), and an out-of-scope noise city (Austin).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from yelp_lab.constants import RAW_YELP_FILES


def build_synthetic_yelp_tables() -> dict[str, list[dict[str, Any]]]:
    """Return synthetic rows for all 5 Yelp Open Dataset tables."""
    businesses: list[dict[str, Any]] = [
        # --- Primary metro: Philadelphia (PA) ---
        {
            "business_id": "syn_biz_phl_001",
            "name": "Synthetic Bistro Alpha",
            "address": "100 Fake Market St",
            "city": "Philadelphia",
            "state": "PA",
            "postal_code": "19103",
            "latitude": 39.9526,
            "longitude": -75.1652,
            "stars": 4.5,  # Deliberately misleading end-of-dataset snapshot
            "review_count": 999,
            "is_open": 1,
            "attributes": {
                "RestaurantsPriceRange2": "2",
                "OutdoorSeating": "True",
                "Alcohol": "u'full_bar'",
                "WiFi": "u'free'",
                "Ambience": "{'romantic': False, 'intimate': False, 'casual': True}",
            },
            "categories": "Restaurants, Sandwiches, Breakfast & Brunch",
            "hours": {
                "Monday": "8:0-22:0",
                "Tuesday": "8:0-22:0",
                "Wednesday": "8:0-22:0",
                "Thursday": "8:0-23:0",
                "Friday": "8:0-1:0",
                "Saturday": "9:0-1:30",
                "Sunday": "9:0-21:0",
            },
        },
        {
            "business_id": "syn_biz_phl_002",
            "name": "Synthetic Diner Beta",
            "address": "200 Fake Chestnut St",
            "city": "Philadelphia",
            "state": "PA",
            "postal_code": "19104",
            "latitude": 39.9550,
            "longitude": -75.1900,
            "stars": 1.5,
            "review_count": 888,
            "is_open": 1,
            "attributes": {
                "RestaurantsPriceRange2": "1",
                "OutdoorSeating": "False",
                "Alcohol": "'none'",
                "WiFi": "None",
                "GoodForKids": "True",
            },
            "categories": "Restaurants, Burgers, American (Traditional)",
            "hours": {
                "Monday": "7:0-20:0",
                "Tuesday": "7:0-20:0",
                "Wednesday": "7:0-20:0",
                "Thursday": "7:0-20:0",
                "Friday": "7:0-21:0",
            },
        },
        {
            "business_id": "syn_biz_phl_003",
            "name": "Synthetic Espresso Gamma",
            "address": "300 Fake Walnut St",
            "city": "Philadelphia",
            "state": "PA",
            "postal_code": "19107",
            "latitude": 39.9488,
            "longitude": -75.1580,
            "stars": 4.0,
            "review_count": 250,
            "is_open": 1,
            "attributes": {
                "RestaurantsPriceRange2": "2",
                "WiFi": "u'free'",
                "OutdoorSeating": "None",
            },
            "categories": "Coffee & Tea, Cafes, Bakeries",
            "hours": None,
        },
        {
            "business_id": "syn_biz_phl_004",
            "name": "Synthetic Auto Delta",
            "address": "400 Fake Girard Ave",
            "city": "Philadelphia",
            "state": "PA",
            "postal_code": "19123",
            "latitude": 39.9690,
            "longitude": -75.1450,
            "stars": 2.5,
            "review_count": 42,
            "is_open": 1,
            "attributes": None,
            "categories": "Automotive, Auto Repair",
            "hours": {
                "Monday": "8:0-17:30",
                "Tuesday": "8:0-17:30",
                "Wednesday": "8:0-17:30",
                "Thursday": "8:0-17:30",
                "Friday": "8:0-17:0",
            },
        },
        {
            "business_id": "syn_biz_phl_005",
            "name": "Synthetic ColdStart Epsilon",
            "address": "500 Fake South St",
            "city": "Philadelphia",
            "state": "PA",
            "postal_code": "19147",
            "latitude": 39.9410,
            "longitude": -75.1510,
            "stars": 3.5,
            "review_count": 15,
            "is_open": 1,
            "attributes": {
                "RestaurantsPriceRange2": "2",
                "OutdoorSeating": "True",
            },
            "categories": "Restaurants, Pizza",
            "hours": {
                "Friday": "16:0-0:0",
                "Saturday": "12:0-0:0",
            },
        },
        {
            "business_id": "syn_biz_phl_006",
            "name": "Synthetic NullCat Zeta",
            "address": "600 Fake Arch St",
            "city": "Philadelphia",
            "state": "PA",
            "postal_code": "19102",
            "latitude": 39.9540,
            "longitude": -75.1660,
            "stars": 3.0,
            "review_count": 5,
            "is_open": 0,
            "attributes": {},
            "categories": None,
            "hours": None,
        },
        # --- Holdout metro: Tampa (FL) ---
        {
            "business_id": "syn_biz_tpa_001",
            "name": "Synthetic Gulf Kitchen One",
            "address": "100 Fake Bayshore Blvd",
            "city": "Tampa",
            "state": "FL",
            "postal_code": "33602",
            "latitude": 27.9506,
            "longitude": -82.4572,
            "stars": 4.5,
            "review_count": 500,
            "is_open": 1,
            "attributes": {
                "RestaurantsPriceRange2": "2",
                "OutdoorSeating": "True",
                "Alcohol": "u'beer_and_wine'",
                "Ambience": "{'romantic': False, 'casual': True}",
            },
            "categories": "Restaurants, Seafood, Cuban",
            "hours": {
                "Wednesday": "11:0-22:0",
                "Thursday": "11:0-22:0",
                "Friday": "11:0-23:30",
                "Saturday": "11:0-0:30",
            },
        },
        {
            "business_id": "syn_biz_tpa_002",
            "name": "Synthetic Bay Grill Two",
            "address": "200 Fake Howard Ave",
            "city": "Tampa",
            "state": "FL",
            "postal_code": "33606",
            "latitude": 27.9370,
            "longitude": -82.4820,
            "stars": 2.0,
            "review_count": 310,
            "is_open": 1,
            "attributes": {
                "RestaurantsPriceRange2": "1",
                "WiFi": "'no'",
                "OutdoorSeating": "False",
            },
            "categories": "Restaurants, Tacos, Mexican",
            "hours": {
                "Monday": "11:0-21:0",
                "Tuesday": "11:0-21:0",
            },
        },
        {
            "business_id": "syn_biz_tpa_003",
            "name": "Synthetic Tampa ColdStart Three",
            "address": "300 Fake Kennedy Blvd",
            "city": "Tampa",
            "state": "FL",
            "postal_code": "33609",
            "latitude": 27.9440,
            "longitude": -82.5050,
            "stars": 4.0,
            "review_count": 12,
            "is_open": 1,
            "attributes": None,
            "categories": "Coffee & Tea, Cafes",
            "hours": None,
        },
        # --- Out-of-scope noise city: Austin (TX) ---
        {
            "business_id": "syn_biz_aus_001",
            "name": "Synthetic Noise BBQ",
            "address": "999 Fake Congress Ave",
            "city": "Austin",
            "state": "TX",
            "postal_code": "78701",
            "latitude": 30.2672,
            "longitude": -97.7431,
            "stars": 5.0,
            "review_count": 777,
            "is_open": 1,
            "attributes": {"RestaurantsPriceRange2": "2"},
            "categories": "Restaurants, Barbeque",
            "hours": {"Saturday": "11:0-18:0"},
        },
    ]

    users: list[dict[str, Any]] = [
        _make_user("syn_usr_001", "TestUserOne", "2011-04-10 09:00:00", 120, 4.4),
        _make_user("syn_usr_002", "TestUserTwo", "2012-08-15 14:30:00", 85, 2.1),
        _make_user("syn_usr_003", "TestUserThree", "2013-02-20 11:15:00", 45, 3.8),
        _make_user("syn_usr_004", "TestUserFour", "2014-01-05 18:45:00", 30, 1.9),
        _make_user("syn_usr_005", "TestUserFive", "2015-06-12 08:20:00", 22, 4.1),
        _make_user("syn_usr_006", "TestUserSix", "2016-11-01 16:00:00", 14, 3.2),
        _make_user("syn_usr_007", "TestUserCold2019", "2019-02-01 10:00:00", 3, 2.0),
        _make_user("syn_usr_008", "TestUserCold2020", "2020-05-01 12:00:00", 2, 1.5),
        _make_user("syn_usr_009", "TestUserTampaA", "2014-07-04 15:00:00", 60, 4.3),
        _make_user("syn_usr_010", "TestUserTampaB", "2017-03-19 19:10:00", 18, 2.4),
    ]

    reviews: list[dict[str, Any]] = [
        # --- Warm-up (< 2015, Philadelphia) ---
        _make_review(
            "syn_rev_001",
            "syn_usr_001",
            "syn_biz_phl_001",
            5.0,
            "2014-03-10 12:30:00",
            "Fresh bread, warm service, and fantastic brunch plates.",
            useful=4,
        ),
        _make_review(
            "syn_rev_002",
            "syn_usr_002",
            "syn_biz_phl_001",
            4.0,
            "2014-08-18 18:15:00",
            "Solid sandwiches and quick counter staff even during dinner rush.",
            useful=1,
        ),
        _make_review(
            "syn_rev_003",
            "syn_usr_002",
            "syn_biz_phl_002",
            1.0,
            "2014-05-22 19:45:00",
            "Cold burger, dirty table, and rude staff! Never coming back.",
            useful=6,
            funny=1,
        ),
        _make_review(
            "syn_rev_004",
            "syn_usr_003",
            "syn_biz_phl_002",
            2.0,
            "2014-10-03 13:10:00",
            "Long wait for soggy fries and wrong order.",
            useful=2,
        ),
        _make_review(
            "syn_rev_005",
            "syn_usr_001",
            "syn_biz_phl_003",
            5.0,
            "2014-09-12 08:45:00",
            "Great espresso, flaky croissants, and quiet wifi seating.",
            useful=3,
            cool=2,
        ),
        _make_review(
            "syn_rev_006",
            "syn_usr_004",
            "syn_biz_phl_004",
            2.0,
            "2014-11-19 16:00:00",
            "Overcharged for basic brake work and missed the promised pickup time.",
            useful=5,
        ),
        # --- Train (2015-2017, Philadelphia) ---
        _make_review(
            "syn_rev_007",
            "syn_usr_003",
            "syn_biz_phl_001",
            5.0,
            "2015-02-14 11:00:00",
            "Consistent brunch favorite with friendly servers and hot coffee.",
        ),
        _make_review(
            "syn_rev_008",
            "syn_usr_004",
            "syn_biz_phl_001",
            2.0,
            "2015-07-04 13:20:00",
            "Slow service and lukewarm soup today, disappointing visit.",
        ),
        _make_review(
            "syn_rev_009",
            "syn_usr_001",
            "syn_biz_phl_002",
            2.0,
            "2015-04-09 18:30:00",
            "Greasy food and sticky booths; manager ignored our complaint.",
        ),
        _make_review(
            "syn_rev_010",
            "syn_usr_005",
            "syn_biz_phl_002",
            1.0,
            "2015-11-28 20:00:00",
            "TERRIBLE wait! Waited 45 minutes for burnt food and rude service!",
        ),
        _make_review(
            "syn_rev_011",
            "syn_usr_003",
            "syn_biz_phl_003",
            4.0,
            "2015-09-15 09:30:00",
            "Smooth pour-over coffee and friendly baristas.",
        ),
        _make_review(
            "syn_rev_012",
            "syn_usr_002",
            "syn_biz_phl_004",
            1.0,
            "2015-12-02 15:10:00",
            "Horrible communication, hidden fees, and check engine light came back.",
        ),
        # Exact same-timestamp tie on syn_biz_phl_001 to verify strict prior_date < t_anchor
        _make_review(
            "syn_rev_013",
            "syn_usr_005",
            "syn_biz_phl_001",
            5.0,
            "2016-06-15 12:00:00",
            "Delicious roast pork sandwich and crisp greens.",
        ),
        _make_review(
            "syn_rev_014",
            "syn_usr_006",
            "syn_biz_phl_001",
            1.0,
            "2016-06-15 12:00:00",
            "Wrong order and very slow kitchen during lunch.",
        ),
        _make_review(
            "syn_rev_015",
            "syn_usr_004",
            "syn_biz_phl_002",
            1.0,
            "2016-03-21 19:00:00",
            "Cold food, rude waiter, and overcharged on the bill.",
        ),
        _make_review(
            "syn_rev_016",
            "syn_usr_006",
            "syn_biz_phl_002",
            3.0,
            "2016-09-10 14:00:00",
            "Average diner meal; nothing special but staff tried hard.",
        ),
        _make_review(
            "syn_rev_017",
            "syn_usr_005",
            "syn_biz_phl_003",
            5.0,
            "2016-10-08 08:15:00",
            "Best latte in center city and fresh pastries every morning.",
        ),
        _make_review(
            "syn_rev_018",
            "syn_usr_001",
            "syn_biz_phl_004",
            4.0,
            "2016-05-11 16:40:00",
            "Fair inspection price and clear explanation of the tire wear.",
        ),
        _make_review(
            "syn_rev_019",
            "syn_usr_001",
            "syn_biz_phl_001",
            4.0,
            "2017-03-18 10:45:00",
            "Warm hospitality and generous brunch portions.",
        ),
        _make_review(
            "syn_rev_020",
            "syn_usr_002",
            "syn_biz_phl_002",
            1.0,
            "2017-06-29 19:25:00",
            "Unclean dining room and raw burger patty. Awful experience.",
        ),
        _make_review(
            "syn_rev_021",
            "syn_usr_006",
            "syn_biz_phl_003",
            5.0,
            "2017-08-14 10:00:00",
            "Cozy cafe with bright espresso and welcoming atmosphere.",
        ),
        _make_review(
            "syn_rev_022",
            "syn_usr_004",
            "syn_biz_phl_004",
            2.0,
            "2017-11-05 14:30:00",
            "Had to return twice because the alignment was still off.",
        ),
        # --- Validation (2018, Philadelphia) ---
        _make_review(
            "syn_rev_023",
            "syn_usr_003",
            "syn_biz_phl_001",
            5.0,
            "2018-02-11 12:10:00",
            "Excellent food and attentive staff as always.",
        ),
        _make_review(
            "syn_rev_024",
            "syn_usr_004",
            "syn_biz_phl_002",
            1.0,
            "2018-04-22 18:50:00",
            "Cold food and terrible service; waited forever for the check.",
        ),
        _make_review(
            "syn_rev_025",
            "syn_usr_005",
            "syn_biz_phl_003",
            4.0,
            "2018-07-03 09:05:00",
            "Great cold brew and fast service before work.",
        ),
        _make_review(
            "syn_rev_026",
            "syn_usr_002",
            "syn_biz_phl_004",
            2.0,
            "2018-09-17 15:45:00",
            "Rude desk clerk and surprise diagnostic charge.",
        ),
        _make_review(
            "syn_rev_027",
            "syn_usr_006",
            "syn_biz_phl_006",
            3.0,
            "2018-10-30 13:00:00",
            "Brand new spot with sparse menu and decent service.",
        ),
        _make_review(
            "syn_rev_028",
            "syn_usr_001",
            "syn_biz_phl_001",
            4.0,
            "2018-12-08 11:30:00",
            "Reliable neighborhood bistro with tasty seasonal specials.",
        ),
        # --- Test A (2019, Philadelphia) ---
        _make_review(
            "syn_rev_029",
            "syn_usr_005",
            "syn_biz_phl_001",
            5.0,
            "2019-02-19 12:45:00",
            "Great lunch sandwich and super friendly server.",
        ),
        _make_review(
            "syn_rev_030",
            "syn_usr_007",
            "syn_biz_phl_002",
            1.0,
            "2019-03-14 19:15:00",
            "First time here and it was awful: cold food and rude staff!",
        ),
        _make_review(
            "syn_rev_031",
            "syn_usr_003",
            "syn_biz_phl_003",
            5.0,
            "2019-05-20 08:30:00",
            "Wonderful cappuccino and fresh almond croissant.",
        ),
        _make_review(
            "syn_rev_032",
            "syn_usr_004",
            "syn_biz_phl_004",
            2.0,
            "2019-07-08 16:15:00",
            "Overpriced repair and delayed return by two days.",
        ),
        # Cold-start business (syn_biz_phl_005) + repeat user
        _make_review(
            "syn_rev_033",
            "syn_usr_001",
            "syn_biz_phl_005",
            4.0,
            "2019-08-12 18:00:00",
            "Crisp crust and fresh basil on opening week.",
        ),
        # Cold-start user (syn_usr_007) second review on low-history business
        _make_review(
            "syn_rev_034",
            "syn_usr_007",
            "syn_biz_phl_005",
            2.0,
            "2019-10-25 20:10:00",
            "Delivery arrived cold and missing our garlic knots.",
        ),
        _make_review(
            "syn_rev_035",
            "syn_usr_006",
            "syn_biz_phl_001",
            4.0,
            "2019-11-30 13:20:00",
            "Busy weekend brunch but food came out hot and delicious.",
        ),
        # --- Test B (2020-2021, Philadelphia: temporal drift / higher neg rate) ---
        _make_review(
            "syn_rev_036",
            "syn_usr_003",
            "syn_biz_phl_001",
            2.0,
            "2020-06-15 17:45:00",
            "Takeout bag leaked and long curbside wait during dinner.",
        ),
        _make_review(
            "syn_rev_037",
            "syn_usr_008",
            "syn_biz_phl_002",
            1.0,
            "2020-08-09 19:30:00",
            "Cold takeout food, missing items, and rude phone response!",
        ),
        _make_review(
            "syn_rev_038",
            "syn_usr_005",
            "syn_biz_phl_003",
            4.0,
            "2020-11-12 09:00:00",
            "Quick contactless pickup and great hot drip coffee.",
        ),
        _make_review(
            "syn_rev_039",
            "syn_usr_002",
            "syn_biz_phl_004",
            1.0,
            "2021-02-18 14:20:00",
            "Long parts delay, poor communication, and overpriced bill.",
        ),
        _make_review(
            "syn_rev_040",
            "syn_usr_008",
            "syn_biz_phl_005",
            2.0,
            "2021-05-04 19:00:00",
            "Burnt pizza crust and 50 minute late delivery.",
        ),
        _make_review(
            "syn_rev_041",
            "syn_usr_001",
            "syn_biz_phl_001",
            5.0,
            "2021-09-22 12:30:00",
            "Patio dining is back and the sandwiches are stellar again.",
        ),
        # --- Holdout metro warm-up (< 2019, Tampa) ---
        _make_review(
            "syn_rev_042",
            "syn_usr_009",
            "syn_biz_tpa_001",
            5.0,
            "2018-03-11 13:00:00",
            "Fresh gulf shrimp, pressed cuban sandwich, and breezy bay patio.",
        ),
        _make_review(
            "syn_rev_043",
            "syn_usr_001",
            "syn_biz_tpa_001",
            4.0,
            "2018-09-02 18:20:00",
            "Friendly service and tasty key lime pie on our Tampa trip.",
        ),
        _make_review(
            "syn_rev_044",
            "syn_usr_010",
            "syn_biz_tpa_002",
            1.0,
            "2018-05-19 20:00:00",
            "Soggy tacos, slow kitchen, and rude server.",
        ),
        _make_review(
            "syn_rev_045",
            "syn_usr_009",
            "syn_biz_tpa_002",
            2.0,
            "2018-11-14 19:10:00",
            "Cold rice, wrong order, and dirty patio tables.",
        ),
        # --- Test C (2019, Tampa: zero-retrain cross-city holdout) ---
        _make_review(
            "syn_rev_046",
            "syn_usr_009",
            "syn_biz_tpa_001",
            5.0,
            "2019-02-24 12:40:00",
            "Amazing grouper sandwich and warm hospitality near the bay.",
        ),
        _make_review(
            "syn_rev_047",
            "syn_usr_010",
            "syn_biz_tpa_002",
            1.0,
            "2019-04-16 19:35:00",
            "Terrible wait, lukewarm food, and overcharged on drinks!",
        ),
        _make_review(
            "syn_rev_048",
            "syn_usr_001",
            "syn_biz_tpa_002",
            2.0,
            "2019-07-21 18:15:00",
            "Disappointing tacos and unhelpful staff during dinner rush.",
        ),
        # Cold-start Tampa business (syn_biz_tpa_003)
        _make_review(
            "syn_rev_049",
            "syn_usr_009",
            "syn_biz_tpa_003",
            5.0,
            "2019-08-05 08:50:00",
            "Smooth iced coffee and friendly baristas in South Tampa.",
        ),
        _make_review(
            "syn_rev_050",
            "syn_usr_010",
            "syn_biz_tpa_001",
            4.0,
            "2019-10-12 13:15:00",
            "Solid seafood lunch and quick table turnover.",
        ),
        # --- Out-of-scope noise city reviews (Austin) ---
        _make_review(
            "syn_rev_051",
            "syn_usr_001",
            "syn_biz_aus_001",
            5.0,
            "2019-04-01 12:00:00",
            "Smoky brisket worth the line in downtown Austin.",
        ),
        _make_review(
            "syn_rev_052",
            "syn_usr_002",
            "syn_biz_aus_001",
            1.0,
            "2019-09-09 14:00:00",
            "Sold out of ribs before noon.",
        ),
    ]

    tips: list[dict[str, Any]] = [
        {
            "user_id": "syn_usr_001",
            "business_id": "syn_biz_phl_001",
            "text": "Order the weekend brunch early before the patio fills up.",
            "date": "2014-06-01 10:30:00",
            "compliment_count": 2,
        },
        {
            "user_id": "syn_usr_003",
            "business_id": "syn_biz_phl_001",
            "text": "Fresh sourdough arrives at 11am.",
            "date": "2017-05-12 11:15:00",
            "compliment_count": 1,
        },
        {
            "user_id": "syn_usr_002",
            "business_id": "syn_biz_phl_002",
            "text": "Check your receipt carefully and skip the fries.",
            "date": "2015-08-20 19:00:00",
            "compliment_count": 0,
        },
        {
            "user_id": "syn_usr_004",
            "business_id": "syn_biz_phl_002",
            "text": "Expect a 30 minute wait on Friday nights.",
            "date": "2019-01-10 18:45:00",
            "compliment_count": 1,
        },
        {
            "user_id": "syn_usr_005",
            "business_id": "syn_biz_phl_003",
            "text": "Great outlets along the back wall for laptop work.",
            "date": "2016-04-03 09:20:00",
            "compliment_count": 3,
        },
        {
            "user_id": "syn_usr_009",
            "business_id": "syn_biz_tpa_001",
            "text": "Sit on the shaded patio for the bay breeze.",
            "date": "2018-06-15 12:10:00",
            "compliment_count": 1,
        },
        {
            "user_id": "syn_usr_010",
            "business_id": "syn_biz_tpa_002",
            "text": "Kitchen slows way down after 7pm.",
            "date": "2018-10-05 19:30:00",
            "compliment_count": 0,
        },
        {
            "user_id": "syn_usr_001",
            "business_id": "syn_biz_aus_001",
            "text": "Arrive before 11am for brisket.",
            "date": "2019-03-01 10:00:00",
            "compliment_count": 0,
        },
    ]

    checkins: list[dict[str, Any]] = [
        {
            "business_id": "syn_biz_phl_001",
            "date": (
                "2014-04-12 12:00:00, 2015-01-19 18:30:00, "
                "2016-06-14 11:45:00, 2018-11-22 13:15:00, 2020-07-04 17:00:00"
            ),
        },
        {
            "business_id": "syn_biz_phl_002",
            "date": "2014-05-01 19:00:00, 2016-02-14 20:15:00, 2019-01-20 18:00:00",
        },
        {
            "business_id": "syn_biz_phl_003",
            "date": "2014-10-10 08:30:00, 2015-05-05 09:00:00, 2018-08-08 08:45:00",
        },
        {
            "business_id": "syn_biz_tpa_001",
            "date": "2018-04-01 12:30:00, 2018-12-15 18:45:00, 2019-05-01 13:00:00",
        },
        {
            "business_id": "syn_biz_tpa_002",
            "date": "2018-07-20 19:15:00",
        },
        {
            "business_id": "syn_biz_aus_001",
            "date": "2019-03-15 11:30:00",
        },
    ]

    return {
        "business": businesses,
        "user": users,
        "review": reviews,
        "tip": tips,
        "checkin": checkins,
    }


def _make_user(
    user_id: str,
    name: str,
    yelping_since: str,
    review_count: int,
    average_stars: float,
) -> dict[str, Any]:
    return {
        "user_id": user_id,
        "name": name,
        "review_count": review_count,
        "yelping_since": yelping_since,
        "useful": review_count * 2,
        "funny": review_count // 3,
        "cool": review_count // 2,
        "elite": "2017,2018" if review_count > 50 else "",
        "friends": "None",
        "fans": review_count // 10,
        "average_stars": average_stars,
        "compliment_hot": 0,
        "compliment_more": 0,
        "compliment_profile": 0,
        "compliment_cute": 0,
        "compliment_list": 0,
        "compliment_note": 1,
        "compliment_plain": 1,
        "compliment_cool": 0,
        "compliment_funny": 0,
        "compliment_writer": 0,
        "compliment_photos": 0,
    }


def _make_review(
    review_id: str,
    user_id: str,
    business_id: str,
    stars: float,
    date: str,
    text: str,
    *,
    useful: int = 0,
    funny: int = 0,
    cool: int = 0,
) -> dict[str, Any]:
    return {
        "review_id": review_id,
        "user_id": user_id,
        "business_id": business_id,
        "stars": stars,
        "useful": useful,
        "funny": funny,
        "cool": cool,
        "text": text,
        "date": date,
    }


def write_synthetic_yelp_dataset(
    out_dir: Path,
    tables: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Path]:
    """Write the 5 synthetic Yelp NDJSON tables into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = tables if tables is not None else build_synthetic_yelp_tables()
    written: dict[str, Path] = {}
    for table_name, filename in RAW_YELP_FILES.items():
        path = out_dir / filename
        lines = [json.dumps(row, sort_keys=False) for row in payload[table_name]]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written[table_name] = path
    return written


if __name__ == "__main__":
    default_dir = Path(__file__).resolve().parent / "raw_yelp"
    write_synthetic_yelp_dataset(default_dir)
