-- rel-event stored as a normalized schema: event location as city -> state -> country,
-- user attributes as dimensions, attendance status as a dimension. Lossless.
DROP TABLE IF EXISTS s_country, s_state, s_city, s_event, s_locale, s_timezone, s_gender, s_ulocation,
  s_user, s_status, s_attend CASCADE;
CREATE TABLE s_country AS SELECT row_number() OVER (ORDER BY c) AS country_id, c AS name
  FROM (SELECT DISTINCT coalesce(country, '') AS c FROM events) x;
CREATE TABLE s_state AS SELECT row_number() OVER (ORDER BY x.s, x.c) AS state_id, x.s AS name, co.country_id
  FROM (SELECT DISTINCT coalesce(state, '') AS s, coalesce(country, '') AS c FROM events) x JOIN s_country co ON co.name = x.c;
CREATE TABLE s_city AS SELECT row_number() OVER (ORDER BY x.ci, x.s, x.c) AS city_id, x.ci AS name, st.state_id
  FROM (SELECT DISTINCT coalesce(city, '') AS ci, coalesce(state, '') AS s, coalesce(country, '') AS c FROM events) x
  JOIN s_country co ON co.name = x.c JOIN s_state st ON st.country_id = co.country_id AND st.name = x.s;
CREATE TABLE s_event AS SELECT e.event_id, e.user_id AS creator_id, e.start_time, ci.city_id, e.zip, e.lat, e.lng
  FROM events e JOIN s_country co ON co.name = coalesce(e.country, '')
  JOIN s_state st ON st.country_id = co.country_id AND st.name = coalesce(e.state, '')
  JOIN s_city ci ON ci.state_id = st.state_id AND ci.name = coalesce(e.city, '');
CREATE TABLE s_locale AS SELECT row_number() OVER (ORDER BY v) AS locale_id, v AS name FROM (SELECT DISTINCT coalesce(locale, '') AS v FROM users) x;
CREATE TABLE s_timezone AS SELECT row_number() OVER (ORDER BY v) AS tz_id, v AS utc_offset FROM (SELECT DISTINCT coalesce(timezone, -99999) AS v FROM users) x;
CREATE TABLE s_gender AS SELECT row_number() OVER (ORDER BY v) AS gender_id, v AS name FROM (SELECT DISTINCT coalesce(gender, '') AS v FROM users) x;
CREATE TABLE s_ulocation AS SELECT row_number() OVER (ORDER BY v) AS ulocation_id, v AS name FROM (SELECT DISTINCT coalesce(location, '') AS v FROM users) x;
CREATE TABLE s_user AS SELECT u.user_id, l.locale_id, u.birthyear, g.gender_id, u.joinedat, ul.ulocation_id, tz.tz_id
  FROM users u JOIN s_locale l ON l.name = coalesce(u.locale, '') JOIN s_gender g ON g.name = coalesce(u.gender, '')
  JOIN s_ulocation ul ON ul.name = coalesce(u.location, '') JOIN s_timezone tz ON tz.utc_offset = coalesce(u.timezone, -99999);
CREATE TABLE s_status AS SELECT row_number() OVER (ORDER BY v) AS status_id, v AS name FROM (SELECT DISTINCT status AS v FROM event_attendees) x;
CREATE TABLE s_attend AS SELECT ea.event AS event_id, ea.user_id, st.status_id, ea.start_time
  FROM event_attendees ea JOIN s_status st ON st.name = ea.status;
ALTER TABLE s_country ADD PRIMARY KEY (country_id);
ALTER TABLE s_state ADD PRIMARY KEY (state_id);
ALTER TABLE s_city ADD PRIMARY KEY (city_id);
ALTER TABLE s_event ADD PRIMARY KEY (event_id);
ALTER TABLE s_locale ADD PRIMARY KEY (locale_id);
ALTER TABLE s_timezone ADD PRIMARY KEY (tz_id);
ALTER TABLE s_gender ADD PRIMARY KEY (gender_id);
ALTER TABLE s_ulocation ADD PRIMARY KEY (ulocation_id);
ALTER TABLE s_user ADD PRIMARY KEY (user_id);
ALTER TABLE s_status ADD PRIMARY KEY (status_id);
CREATE INDEX ON s_state (country_id);
CREATE INDEX ON s_city (state_id);
CREATE INDEX ON s_event (city_id);
CREATE INDEX ON s_event (creator_id, start_time);
CREATE INDEX ON s_user (locale_id);
CREATE INDEX ON s_attend (user_id, start_time);
CREATE INDEX ON s_attend (event_id);
ANALYZE s_country; ANALYZE s_state; ANALYZE s_city; ANALYZE s_event; ANALYZE s_locale; ANALYZE s_timezone;
ANALYZE s_gender; ANALYZE s_ulocation; ANALYZE s_user; ANALYZE s_status; ANALYZE s_attend;
