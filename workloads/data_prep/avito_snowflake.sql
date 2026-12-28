-- Avito is already a snowflake (searchstream -> searchinfo -> userinfo/location/category,
-- adsinfo -> location/category). Only the location and category hierarchies are made explicit.
DROP TABLE IF EXISTS s_region, s_city, s_loc, s_pcat, s_cat CASCADE;
CREATE TABLE s_region AS SELECT DISTINCT regionid::bigint AS region_id FROM location WHERE regionid IS NOT NULL;
CREATE TABLE s_city AS SELECT row_number() OVER (ORDER BY regionid, cityid) AS city_key, regionid::bigint AS region_id, cityid::bigint AS city_id
  FROM (SELECT DISTINCT regionid, cityid FROM location WHERE regionid IS NOT NULL) x;
CREATE TABLE s_loc AS SELECT l.locationid, l.level::int AS level, c.city_key FROM location l
  LEFT JOIN s_city c ON c.region_id = l.regionid::bigint AND c.city_id IS NOT DISTINCT FROM l.cityid::bigint;
CREATE TABLE s_pcat AS SELECT DISTINCT parentcategoryid AS pcat_id FROM category;
CREATE TABLE s_cat AS SELECT categoryid, level, parentcategoryid AS pcat_id, subcategoryid FROM category;
ALTER TABLE s_region ADD PRIMARY KEY (region_id);
ALTER TABLE s_city ADD PRIMARY KEY (city_key);
ALTER TABLE s_loc ADD PRIMARY KEY (locationid);
ALTER TABLE s_pcat ADD PRIMARY KEY (pcat_id);
ALTER TABLE s_cat ADD PRIMARY KEY (categoryid);
CREATE INDEX ON s_city (region_id);
CREATE INDEX IF NOT EXISTS idx_searchinfo_locationid ON searchinfo (locationid);
CREATE INDEX IF NOT EXISTS idx_visitstream_userid ON visitstream (userid);
ANALYZE s_region; ANALYZE s_city; ANALYZE s_loc; ANALYZE s_pcat; ANALYZE s_cat;
