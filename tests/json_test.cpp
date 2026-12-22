#include "support/json.h"

#include "test.h"

using namespace mlc;

TEST(parses_every_kind_of_value) {
  const Json json = Json::parse(R"({
    "name": "a \"quoted\"\nname", "shape": [1, 28], "eps": 1e-06, "big": 4294967296,
    "yes": true, "nothing": null, "empty": {}, "none": []
  })");
  CHECK(json.at("name").asString() == "a \"quoted\"\nname");
  CHECK(json.at("shape").asArray().size() == 2);
  CHECK(json.at("shape").asArray()[1].asInteger() == 28);
  CHECK(json.at("eps").asNumber() == 1e-6);
  CHECK(json.at("big").asInteger() == int64_t{4294967296});
  CHECK(json.at("big").asNumber() == 4294967296.0);
  CHECK(json.at("empty").asObject().empty());
  CHECK(json.at("none").asArray().empty());
  CHECK(json.has("yes") && !json.has("no"));
}

TEST(rejects_bad_json) {
  CHECK_THROWS(Json::parse(""), "unexpected end");
  CHECK_THROWS(Json::parse("[1, 2"), "unexpected end");
  CHECK_THROWS(Json::parse("[1 2]"), "expected ']'");
  CHECK_THROWS(Json::parse("{\"a\" 1}"), "expected ':'");
  CHECK_THROWS(Json::parse("{\"a\": 1, \"a\": 2}"), "repeated key 'a'");
  CHECK_THROWS(Json::parse("\"open"), "not closed");
  CHECK_THROWS(Json::parse("1.2.3"), "invalid number '1.2.3'");
  CHECK_THROWS(Json::parse("99999999999999999999"), "invalid number");
  CHECK_THROWS(Json::parse("[1] x"), "after the end");
  CHECK_THROWS(Json::parse("[\n1,\n?]"), "line 3");
  CHECK_THROWS(Json::parse(std::string(1000, '[')), "nested too deeply");
}

TEST(checks_types) {
  CHECK_THROWS(Json::parse("1.5").asInteger(), "not a whole number");
  CHECK_THROWS(Json::parse("[]").asObject(), "not an object");
  CHECK_THROWS(Json::parse("{}").at("ops"), "no 'ops'");
}
