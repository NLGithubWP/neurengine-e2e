-- base features + multi-hop friend features (missing = no matching activity = 0)
DROP TABLE IF EXISTS feat2_user_attendance;
CREATE TABLE feat2_user_attendance AS
SELECT f.*,
       coalesce(r10.n_friend_att, 0) AS rf10_friend_att, coalesce(r10.n_events, 0) AS rf10_friend_events,
       coalesce(r11.n_friend_att, 0) AS rf11_friend_att, coalesce(r11.n_events, 0) AS rf11_friend_events,
       coalesce(r12.n_friend_att, 0) AS rf12_friend_att, coalesce(r12.n_events, 0) AS rf12_friend_events,
       coalesce(r13.n_friend_att, 0) AS rf13_friend_att, coalesce(r13.n_events, 0) AS rf13_friend_events,
       coalesce(r14.n_friend_created, 0) AS rf14_friend_created
FROM feat_user_attendance f
LEFT JOIN rf_q10 r10 ON r10.rid = f.rid
LEFT JOIN rf_q11 r11 ON r11.rid = f.rid
LEFT JOIN rf_q12 r12 ON r12.rid = f.rid
LEFT JOIN rf_q13 r13 ON r13.rid = f.rid
LEFT JOIN rf_q14 r14 ON r14.rid = f.rid;
ALTER TABLE feat2_user_attendance ADD PRIMARY KEY (rid);
ANALYZE feat2_user_attendance;
