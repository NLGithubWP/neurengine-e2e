-- multi-hop relational feature over the normalized schema (test/joinheavy/event/q2/q13.sql)
DROP TABLE IF EXISTS rf_q13;
CREATE TABLE rf_q13 AS
SELECT k.rid, count(*) AS n_friend_att, count(DISTINCT ea.event_id) AS n_events
FROM task_user_attendance k, s_user u, s_locale l, s_timezone tz, user_friends f,
     s_attend ea, s_status st, s_event e, s_city ci, s_state s, s_country co
WHERE k.entity_id = u.user_id AND u.locale_id = l.locale_id AND u.tz_id = tz.tz_id
  AND f.user_ = u.user_id AND ea.user_id = f.friend AND ea.status_id = st.status_id
  AND ea.event_id = e.event_id AND e.city_id = ci.city_id AND ci.state_id = s.state_id AND s.country_id = co.country_id
  AND ea.start_time <= k.ts AND ea.start_time > k.ts - interval '56 days'
  AND l.name = 'en_US' AND co.name = 'Canada' AND s.name = 'ON' AND st.name IN ('yes', 'maybe')
GROUP BY k.rid
;
ANALYZE rf_q13;
