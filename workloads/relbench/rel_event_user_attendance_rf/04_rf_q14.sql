-- multi-hop relational feature over the normalized schema (test/joinheavy/event/q2/q14.sql)
DROP TABLE IF EXISTS rf_q14;
CREATE TABLE rf_q14 AS
SELECT k.rid, count(*) AS n_friend_created
FROM task_user_attendance k, s_user u, s_locale l, user_friends f, s_event e, s_attend ea, s_status st, s_city ci, s_state s
WHERE k.entity_id = u.user_id AND u.locale_id = l.locale_id
  AND f.user_ = u.user_id AND e.creator_id = f.friend
  AND ea.event_id = e.event_id AND ea.user_id = u.user_id AND ea.status_id = st.status_id
  AND e.city_id = ci.city_id AND ci.state_id = s.state_id
  AND e.start_time <= k.ts AND e.start_time > k.ts - interval '180 days'
  AND st.name IN ('yes', 'maybe')
GROUP BY k.rid
;
ANALYZE rf_q14;
