const ACTIVE_LABEL_FIELDS = [
  "hip_shoulder_separation",
  "lower_body_dominance",
  "direction",
  "shoulder_horizontal_abduction",
  "torso_velo_z",
  "hip_extension",
  "heel_connection",
  "drift",
  "lead_leg_block",
];

const FIELD_ALLOWED_VALUES = {
  hip_shoulder_separation: new Set(["good", "average", "bad", "unclear"]),
  lower_body_dominance: new Set(["glute", "quad", "mixed", "unclear"]),
  direction: new Set(["good", "bad", "unclear"]),
  shoulder_horizontal_abduction: new Set(["good", "average", "bad", "unclear"]),
  torso_velo_z: new Set(["fast", "slow", "unclear"]),
  hip_extension: new Set(["good", "bad", "unclear"]),
  heel_connection: new Set(["connected", "early_extension", "unclear"]),
  drift: new Set(["good", "average", "bad", "unclear"]),
  lead_leg_block: new Set(["good", "average", "bad", "unclear"]),
};

const FIELD_VALUE_ORDER = {
  hip_shoulder_separation: ["good", "average", "bad", "unclear"],
  lower_body_dominance: ["glute", "mixed", "quad", "unclear"],
  direction: ["good", "bad", "unclear"],
  shoulder_horizontal_abduction: ["good", "average", "bad", "unclear"],
  torso_velo_z: ["fast", "slow", "unclear"],
  hip_extension: ["good", "bad", "unclear"],
  heel_connection: ["connected", "early_extension", "unclear"],
  drift: ["good", "average", "bad", "unclear"],
  lead_leg_block: ["good", "average", "bad", "unclear"],
};

const PILOT_FIELD_METRICS = {
  hip_shoulder_separation: [
    "pitch_speed_mph",
    "max_rotation_hip_shoulder_separation",
    "rotation_hip_shoulder_separation_fp",
  ],
  shoulder_horizontal_abduction: [
    "pitch_speed_mph",
    "shoulder_horizontal_abduction_fp",
    "max_shoulder_horizontal_abduction",
  ],
  torso_velo_z: ["pitch_speed_mph", "max_torso_rotational_velo"],
  hip_extension: [
    "pitch_speed_mph",
    "pelvis_rotation_fp",
    "rotation_hip_shoulder_separation_fp",
    "max_rotation_hip_shoulder_separation",
    "max_torso_rotational_velo",
    "cog_velo_pkh",
    "stride_length",
    "stride_angle",
    "max_rear_hip_flexion",
    "max_rear_hip_internal_rotation_velo",
    "rear_hip_transfer_pkh_fp",
    "rear_hip_generation_pkh_fp",
    "rear_hip_absorption_pkh_fp",
    "lead_hip_transfer_fp_br",
    "lead_hip_generation_fp_br",
    "lead_hip_absorption_fp_br",
    "lead_knee_extension_from_fp_to_br",
    "lead_knee_extension_angular_velo_fp",
    "lead_grf_x_max",
    "lead_grf_y_max",
    "lead_grf_z_max",
    "rear_grf_x_max",
    "rear_grf_y_max",
    "rear_grf_z_max",
  ],
  direction: ["pitch_speed_mph", "stride_length", "stride_angle", "max_cog_velo_x"],
  heel_connection: [
    "pitch_speed_mph",
    "lead_knee_extension_from_fp_to_br",
    "lead_knee_extension_angular_velo_fp",
    "lead_grf_z_max",
  ],
  drift: ["pitch_speed_mph", "cog_velo_pkh", "max_cog_velo_x", "stride_angle"],
  lead_leg_block: [
    "pitch_speed_mph",
    "lead_knee_extension_from_fp_to_br",
    "lead_knee_extension_angular_velo_fp",
    "lead_grf_x_max",
    "lead_grf_z_max",
  ],
};

const PILOT_INTERPRETATION = {
  hip_shoulder_separation: "Highest-priority validation candidate: visual groups align with direct hip-shoulder separation POI metrics and pitch speed.",
  shoulder_horizontal_abduction: "Promising but sample-limited: direct shoulder horizontal abduction metrics move in the expected direction, but the bad group is small.",
  torso_velo_z: "Visual fast/slow maps better to torso rotational velocity than to pitch speed.",
  hip_extension: "Pilot-positive but indirect: good/bad groups separate on speed and several transfer/lead-leg metrics, but POI still lacks direct FP hip extension angles.",
  direction: "Current good/bad rubric likely mixes open stride and cross-fire into one bad group; angle-based categories should be split before strong interpretation.",
  heel_connection: "Contested label: pitch-speed separation should not be treated as a clean mechanism until the rubric is tightened and matched to POI metrics.",
  drift: "More consistent with center-of-mass velocity at PKH than with max COM velocity or pitch speed.",
  lead_leg_block: "Candidate broad lead-leg block label: compare visual groups against lead-knee extension and lead-leg force metrics.",
};

const MAX_WORKERS_PBKDF2_ITERATIONS = 100000;
const MAX_JSON_BODY_BYTES = 16 * 1024;
const MAX_NAME_LENGTH = 64;
const MAX_PASSWORD_LENGTH = 128;
const MIN_PASSWORD_LENGTH = 4;
const SESSION_TTL_MS = 7 * 24 * 60 * 60 * 1000;
const SESSION_COOKIE_NAME = "qm_session";
const CONSENSUS_MIN_COACHES = 2;
const CONSENSUS_MIN_AGREEMENT = 2 / 3;
const CONSENSUS_MIN_AGREEMENT_LABEL = "2/3";

export default {
  async fetch(request, env) {
    try {
      const url = new URL(request.url);
      if (url.pathname === "/api/login" && request.method === "POST") {
        const clientIp = request.headers.get("CF-Connecting-IP") || "unknown";
        const { success } = await env.LOGIN_RATE_LIMITER.limit({ key: clientIp });
        if (!success) {
          return json({ error: "Too many login attempts. Please try again later." }, 429);
        }
        const payload = await login(request, env);
        return json(payload.body, 200, sessionCookie(request, payload.token));
      }
      if (url.pathname === "/api/password" && request.method === "POST") {
        const coachId = await requireSession(request, env);
        return json(await changePassword(request, env, coachId));
      }
      if (url.pathname === "/api/pending" && request.method === "GET") {
        const coachId = await requireSession(request, env);
        return json({ tasks: await pendingTasks(env, coachId) });
      }
      if (url.pathname === "/api/completed" && request.method === "GET") {
        const coachId = await requireSession(request, env);
        return json({ tasks: await completedTasks(env, coachId) });
      }
      if (url.pathname === "/api/labels" && request.method === "POST") {
        const coachId = await requireSession(request, env);
        return json(await saveLabels(request, env, coachId));
      }
      if (url.pathname === "/api/analysis" && request.method === "GET") {
        const coachId = await requireSession(request, env);
        return json(await analysis(env, coachId));
      }
      if (url.pathname === "/api/analysis/recompute" && request.method === "POST") {
        const coachId = await requireSession(request, env);
        await requireAdmin(env, coachId);
        return json(await recomputeAnalysis(env, coachId));
      }
      if (url.pathname === "/api/motion" && request.method === "GET") {
        await requireSession(request, env);
        return motion(request, env);
      }
      if (url.pathname.startsWith("/api/")) {
        return json({ error: "Not found." }, 404);
      }
      if (url.pathname.startsWith("/web_motion/")) {
        await requireSession(request, env);
        return withSecurityHeaders(await env.ASSETS.fetch(request));
      }
      if (url.pathname === "/dashboard") {
        return withSecurityHeaders(await env.ASSETS.fetch(new Request(new URL("/dashboard.html", request.url), request)));
      }
      return withSecurityHeaders(await env.ASSETS.fetch(request));
    } catch (error) {
      const status = error.status || 400;
      const message = error.expose ? error.message : defaultErrorMessage(status);
      return json({ error: message }, status);
    }
  },
};

async function login(request, env) {
  const payload = await readObject(request);
  const name = String(payload.name || "").trim();
  const password = String(payload.password || "");
  validateCoachName(name);
  validatePasswordInput(password, "password");
  const coach = await env.DB.prepare(
    "SELECT id, name, password_hash, must_change_password FROM coaches WHERE name = ?"
  ).bind(name).first();
  if (!coach || !(await verifyPassword(password, coach.password_hash))) {
    throw httpError("Invalid login.", 401);
  }
  const token = crypto.randomUUID() + "." + crypto.randomUUID();
  const createdAt = new Date().toISOString();
  const expiresAt = new Date(Date.now() + SESSION_TTL_MS).toISOString();
  await env.DB.prepare(
    "INSERT INTO sessions (token, coach_id, created_at, expires_at) VALUES (?, ?, ?, ?)"
  ).bind(token, coach.id, createdAt, expiresAt).run();
  return {
    token,
    body: {
      coach_id: coach.id,
      coach_name: coach.name,
      must_change_password: Boolean(coach.must_change_password),
    },
  };
}

async function requireSession(request, env) {
  const header = request.headers.get("Authorization") || "";
  const prefix = "Bearer ";
  const token = header.startsWith(prefix)
    ? header.slice(prefix.length).trim()
    : cookieValue(request, SESSION_COOKIE_NAME);
  if (!token) throw httpError("Authentication required.", 401);
  const row = await env.DB.prepare(
    "SELECT coach_id, expires_at FROM sessions WHERE token = ?"
  ).bind(token).first();
  if (!row) throw httpError("Authentication required.", 401);
  if (Date.parse(row.expires_at) <= Date.now()) {
    await env.DB.prepare("DELETE FROM sessions WHERE token = ?").bind(token).run();
    throw httpError("Authentication required.", 401);
  }
  return row.coach_id;
}

async function requireAdmin(env, coachId) {
  const row = await env.DB.prepare("SELECT is_admin FROM coaches WHERE id = ?").bind(coachId).first();
  if (!row || Number(row.is_admin) !== 1) throw httpError("Admin access required.", 403);
}

async function changePassword(request, env, coachId) {
  const payload = await readObject(request);
  const currentPassword = String(payload.current_password || "");
  const newPassword = String(payload.new_password || "");
  validatePasswordInput(currentPassword, "current_password");
  validatePasswordInput(newPassword, "new_password");
  if (newPassword === "0000") throw httpError("new_password cannot remain 0000.", 400);
  const coach = await env.DB.prepare(
    "SELECT password_hash FROM coaches WHERE id = ?"
  ).bind(coachId).first();
  if (!coach || !(await verifyPassword(currentPassword, coach.password_hash))) {
    throw httpError("Invalid current password.", 401);
  }
  const salt = crypto.randomUUID().replaceAll("-", "");
  const passwordHash = await hashPassword(newPassword, salt);
  await env.DB.prepare(
    "UPDATE coaches SET password_hash = ?, must_change_password = 0 WHERE id = ?"
  ).bind(passwordHash, coachId).run();
  return { ok: true };
}

async function pendingTasks(env, coachId) {
  const rows = await env.DB.prepare(
    `SELECT t.*,
            p.rotation_hip_shoulder_separation_fp,
            p.max_rotation_hip_shoulder_separation,
            p.shoulder_horizontal_abduction_fp,
            p.max_shoulder_horizontal_abduction,
            p.max_torso_rotational_velo,
            p.cog_velo_pkh,
            p.lead_knee_extension_from_fp_to_br,
            p.lead_knee_extension_angular_velo_max
     FROM label_tasks t
     LEFT JOIN poi_metrics p
       ON p.session_pitch = t.session_pitch
     WHERE t.active = 1
       AND (
         SELECT COUNT(DISTINCT l.item_name)
         FROM labels l
         WHERE l.coach_id = ?
           AND l.session_pitch = t.session_pitch
       ) < ?
     ORDER BY t.display_order`
  ).bind(coachId, ACTIVE_LABEL_FIELDS.length).all();
  return rows.results.map((row) => ({
    task_id: row.id,
    display_order: row.display_order,
    session_pitch: row.session_pitch,
    p_throws: row.p_throws,
      active_label_fields: ACTIVE_LABEL_FIELDS,
      poi: {
        rotation_hip_shoulder_separation_fp: row.rotation_hip_shoulder_separation_fp,
        max_rotation_hip_shoulder_separation: row.max_rotation_hip_shoulder_separation,
        shoulder_horizontal_abduction_fp: row.shoulder_horizontal_abduction_fp,
        max_shoulder_horizontal_abduction: row.max_shoulder_horizontal_abduction,
        max_torso_rotational_velo: row.max_torso_rotational_velo,
        cog_velo_pkh: row.cog_velo_pkh,
        lead_knee_extension_from_fp_to_br: row.lead_knee_extension_from_fp_to_br,
        lead_knee_extension_angular_velo_max: row.lead_knee_extension_angular_velo_max,
      },
    }));
}

async function completedTasks(env, coachId) {
  const rows = await env.DB.prepare(
      `SELECT t.*, l.item_name, l.label_value, l.playback_speed,
            p.rotation_hip_shoulder_separation_fp,
            p.max_rotation_hip_shoulder_separation,
            p.shoulder_horizontal_abduction_fp,
            p.max_shoulder_horizontal_abduction,
            p.max_torso_rotational_velo,
            p.cog_velo_pkh,
            p.lead_knee_extension_from_fp_to_br,
            p.lead_knee_extension_angular_velo_max
     FROM label_tasks t
     JOIN labels l
       ON l.session_pitch = t.session_pitch
      AND l.coach_id = ?
     LEFT JOIN poi_metrics p
       ON p.session_pitch = t.session_pitch
     WHERE t.active = 1
       AND t.session_pitch IN (
         SELECT session_pitch
         FROM labels
         WHERE coach_id = ?
         GROUP BY session_pitch
         HAVING COUNT(DISTINCT item_name) = ?
       )
     ORDER BY t.display_order, l.item_name`
  ).bind(coachId, coachId, ACTIVE_LABEL_FIELDS.length).all();
  const byPitch = new Map();
  for (const row of rows.results) {
    if (!byPitch.has(row.session_pitch)) {
      byPitch.set(row.session_pitch, {
        task: {
          task_id: row.id,
          display_order: row.display_order,
          session_pitch: row.session_pitch,
          p_throws: row.p_throws,
            active_label_fields: ACTIVE_LABEL_FIELDS,
            poi: {
              rotation_hip_shoulder_separation_fp: row.rotation_hip_shoulder_separation_fp,
              max_rotation_hip_shoulder_separation: row.max_rotation_hip_shoulder_separation,
              shoulder_horizontal_abduction_fp: row.shoulder_horizontal_abduction_fp,
              max_shoulder_horizontal_abduction: row.max_shoulder_horizontal_abduction,
              max_torso_rotational_velo: row.max_torso_rotational_velo,
              cog_velo_pkh: row.cog_velo_pkh,
              lead_knee_extension_from_fp_to_br: row.lead_knee_extension_from_fp_to_br,
              lead_knee_extension_angular_velo_max: row.lead_knee_extension_angular_velo_max,
            },
          },
        labels: {},
        playbackSpeed: row.playback_speed,
      });
    }
    byPitch.get(row.session_pitch).labels[row.item_name] = row.label_value;
  }
  return [...byPitch.values()];
}

async function saveLabels(request, env, coachId) {
  const payload = await readObject(request);
  const sessionPitch = String(payload.session_pitch || "").trim();
  const playbackSpeed = String(payload.playback_speed || "").trim();
  const labels = payload.labels;
  if (!sessionPitch) throw httpError("session_pitch is required.", 400);
  if (!playbackSpeed) throw httpError("playback_speed is required.", 400);
  if (!labels || typeof labels !== "object" || Array.isArray(labels)) {
    throw httpError("labels must be an object.", 400);
  }
  const provided = Object.keys(labels).sort();
  const expected = [...ACTIVE_LABEL_FIELDS].sort();
  if (provided.join("\n") !== expected.join("\n")) {
    throw httpError("labels must contain exactly the active fields.", 400);
  }
  const task = await env.DB.prepare(
    "SELECT session_pitch FROM label_tasks WHERE session_pitch = ? AND active = 1"
  ).bind(sessionPitch).first();
  if (!task) throw httpError("Requested task is unavailable.", 404);
  for (const itemName of ACTIVE_LABEL_FIELDS) {
    const value = String(labels[itemName] || "").trim();
    if (!FIELD_ALLOWED_VALUES[itemName].has(value)) {
      throw httpError(`Invalid label value for ${itemName}: ${value}`, 400);
    }
  }
  const beforePending = (await pendingTasks(env, coachId)).length;
  const createdAt = new Date().toISOString();
  const statements = ACTIVE_LABEL_FIELDS.map((itemName) =>
    env.DB.prepare(
      `INSERT INTO labels (
        coach_id, session_pitch, item_name, label_value, view_used,
        playback_speed, skipped, skip_reason, notes, created_at
      ) VALUES (?, ?, ?, ?, ?, ?, 0, '', ?, ?)
      ON CONFLICT(coach_id, session_pitch, item_name) DO UPDATE SET
        label_value = excluded.label_value,
        view_used = excluded.view_used,
        playback_speed = excluded.playback_speed,
        skipped = excluded.skipped,
        skip_reason = excluded.skip_reason,
        notes = excluded.notes,
        created_at = excluded.created_at`
    ).bind(
      coachId,
      sessionPitch,
      itemName,
      String(labels[itemName]).trim(),
      "",
      playbackSpeed,
      "",
      createdAt
    )
  );
  try {
    await env.DB.batch(statements);
  } catch (error) {
    throw httpError("Label save failed.", 409);
  }
  const afterPending = (await pendingTasks(env, coachId)).length;
  return {
    ok: true,
    session_pitch: sessionPitch,
    saved_labels: ACTIVE_LABEL_FIELDS.length,
    pending_before: beforePending,
    pending_after: afterPending,
  };
}

async function motion(request, env) {
  const url = new URL(request.url);
  const sessionPitch = url.searchParams.get("session_pitch") || "";
  const task = await env.DB.prepare(
    "SELECT session_pitch FROM label_tasks WHERE session_pitch = ? AND active = 1"
  ).bind(sessionPitch).first();
  if (!task) return json({ error: "Requested task is unavailable." }, 404);
  const assetUrl = new URL(`/web_motion/${sessionPitch}.json`, request.url);
  const assetRequest = new Request(assetUrl.toString(), request);
  const response = await env.ASSETS.fetch(assetRequest);
  if (!response.ok) return json({ error: "Motion data is unavailable." }, 404);
  return withSecurityHeaders(new Response(response.body, {
    status: response.status,
    headers: { "Content-Type": "application/json; charset=utf-8" },
  }));
}

async function analysis(env, coachId) {
  const coachAnalysis = await cachedAnalysis(env, `coach:${coachId}`);
  const allStats = await cachedAnalysis(env, "all");
  const allPayload = allStats.payload.stats ? allStats.payload : { stats: allStats.payload, agreement: [] };
  return {
    dashboard: coachAnalysis.payload.dashboard,
    metric_columns: [],
    my_stats: coachAnalysis.payload.my_stats,
    my_stats_computed_at: coachAnalysis.computed_at,
    all_stats: allPayload.raw_stats ?? null,
    consensus_stats: allPayload.stats,
    all_agreement: allPayload.agreement,
    all_stats_computed_at: allStats.computed_at,
  };
}

async function cachedAnalysis(env, scope) {
  const row = await env.DB.prepare(
    "SELECT payload_json, computed_at FROM analysis_cache WHERE scope = ?"
  ).bind(scope).first();
  if (!row) {
    throw httpError("Analysis cache is empty. Ask an admin to recompute analysis.", 409);
  }
  return {
    payload: JSON.parse(row.payload_json),
    computed_at: row.computed_at,
  };
}

async function recomputeAnalysis(env, computedBy) {
  const computedAt = new Date().toISOString();
  const labelCount = await currentLabelCount(env);
  const coachRows = await env.DB.prepare("SELECT id FROM coaches ORDER BY id").all();
  const statements = [
    cacheStatement(env, "all", {
      raw_stats: await allCoachPilotStats(env),
      stats: await consensusPilotStats(env),
      agreement: await agreementDiagnostics(env),
    }, computedAt, computedBy, labelCount),
  ];
  for (const coach of coachRows.results) {
    const payload = {
      dashboard: await dashboardStats(env, coach.id),
      my_stats: await pilotStats(env, coach.id),
    };
    statements.push(
      cacheStatement(env, `coach:${coach.id}`, payload, computedAt, computedBy, labelCount)
    );
  }
  await env.DB.batch(statements);
  return {
    ok: true,
    computed_at: computedAt,
    cached_scopes: statements.length,
    label_count: labelCount,
  };
}

async function currentLabelCount(env) {
  const row = await env.DB.prepare("SELECT COUNT(*) AS n FROM labels").first();
  return Number(row.n);
}

function cacheStatement(env, scope, payload, computedAt, computedBy, labelCount) {
  return env.DB.prepare(
    `INSERT INTO analysis_cache (scope, payload_json, computed_at, computed_by, label_count)
     VALUES (?, ?, ?, ?, ?)
     ON CONFLICT(scope) DO UPDATE SET
       payload_json = excluded.payload_json,
       computed_at = excluded.computed_at,
       computed_by = excluded.computed_by,
       label_count = excluded.label_count`
  ).bind(scope, JSON.stringify(payload), computedAt, computedBy, labelCount);
}

async function pilotStats(env, coachId = null) {
  const out = [];
  for (const [field, metrics] of Object.entries(PILOT_FIELD_METRICS)) {
    const fieldOut = {
      field,
      interpretation: PILOT_INTERPRETATION[field] || "",
      metrics: [],
    };
    for (const metric of metrics) fieldOut.metrics.push(await groupedMetric(env, field, metric, coachId));
    out.push(fieldOut);
  }
  return out;
}

async function allCoachPilotStats(env) {
  const stats = await pilotStats(env);
  return stats.map((field) => ({
    ...field,
    interpretation: `${field.interpretation} Descriptive only: each coach rating is shown, so the same pitch may appear more than once.`,
    metrics: field.metrics.map((metric) => ({ ...metric, tests: [] })),
  }));
}

async function consensusPilotStats(env) {
  const out = [];
  for (const [field, metrics] of Object.entries(PILOT_FIELD_METRICS)) {
    const fieldOut = {
      field,
      interpretation: `${PILOT_INTERPRETATION[field] || ""} Consensus filter: at least ${CONSENSUS_MIN_COACHES} coaches and top label agreement >= ${CONSENSUS_MIN_AGREEMENT_LABEL}.`,
      metrics: [],
    };
    for (const metric of metrics) fieldOut.metrics.push(await groupedConsensusMetric(env, field, metric));
    out.push(fieldOut);
  }
  return out;
}

async function groupedMetric(env, field, metric, coachId = null) {
  let query =
    `SELECT l.label_value AS value, p.${metric} AS metric_value
     FROM labels l
     JOIN poi_metrics p ON p.session_pitch = l.session_pitch
     WHERE l.item_name = ?
       AND l.skipped = 0
       AND l.label_value <> 'unclear'
       AND p.${metric} IS NOT NULL`;
  const params = [field];
  if (coachId !== null) {
    query += " AND l.coach_id = ?";
    params.push(coachId);
  }
  const rows = await env.DB.prepare(query).bind(...params).all();
  const grouped = new Map();
  for (const row of rows.results) {
    if (!grouped.has(row.value)) grouped.set(row.value, []);
    grouped.get(row.value).push(Number(row.metric_value));
  }
  const orderedValues = orderedFieldValues(field, [...grouped.keys()]);
  const groups = orderedValues.map((value) => {
    const values = grouped.get(value);
    return {
      value,
      values,
      summary: {
        value,
        n: values.length,
        mean: round(mean(values), 4),
        sd: values.length > 1 ? round(sd(values), 4) : null,
      },
    };
  });
  return {
    metric,
    groups: groups.map((group) => group.summary),
    tests: pairwiseWelch(groups),
  };
}

async function groupedConsensusMetric(env, field, metric) {
  const rows = await env.DB.prepare(
    `SELECT l.session_pitch, l.coach_id, l.label_value AS value, p.${metric} AS metric_value
     FROM labels l
     JOIN poi_metrics p ON p.session_pitch = l.session_pitch
     WHERE l.item_name = ?
       AND l.skipped = 0
       AND l.label_value <> 'unclear'
       AND p.${metric} IS NOT NULL`
  ).bind(field).all();
  const byPitch = new Map();
  for (const row of rows.results) {
    if (!byPitch.has(row.session_pitch)) {
      byPitch.set(row.session_pitch, { metricValue: Number(row.metric_value), coaches: new Map() });
    }
    byPitch.get(row.session_pitch).coaches.set(row.coach_id, row.value);
  }
  const grouped = new Map();
  for (const pitch of byPitch.values()) {
    const consensus = consensusValue([...pitch.coaches.values()]);
    if (!consensus) continue;
    if (!grouped.has(consensus.value)) grouped.set(consensus.value, []);
    grouped.get(consensus.value).push(pitch.metricValue);
  }
  const orderedValues = orderedFieldValues(field, [...grouped.keys()]);
  const groups = orderedValues.map((value) => {
    const values = grouped.get(value);
    return {
      value,
      values,
      summary: {
        value,
        n: values.length,
        mean: round(mean(values), 4),
        sd: values.length > 1 ? round(sd(values), 4) : null,
      },
    };
  });
  return {
    metric,
    groups: groups.map((group) => group.summary),
    tests: pairwiseWelch(groups),
  };
}

async function agreementDiagnostics(env) {
  const rows = await env.DB.prepare(
    `SELECT session_pitch, item_name, coach_id, label_value
     FROM labels
     WHERE skipped = 0
       AND label_value <> 'unclear'`
  ).all();
  const byItem = new Map();
  for (const row of rows.results) {
    const key = `${row.session_pitch}\n${row.item_name}`;
    if (!byItem.has(key)) byItem.set(key, { field: row.item_name, coaches: new Map() });
    byItem.get(key).coaches.set(row.coach_id, row.label_value);
  }
  const byField = new Map();
  for (const field of ACTIVE_LABEL_FIELDS) {
    byField.set(field, { field, reviewed_items: 0, consensus_items: 0, label_counts: {} });
  }
  for (const item of byItem.values()) {
    const fieldOut = byField.get(item.field);
    if (!fieldOut) continue;
    const labels = [...item.coaches.values()];
    if (labels.length < CONSENSUS_MIN_COACHES) continue;
    fieldOut.reviewed_items += 1;
    const consensus = consensusValue(labels);
    if (!consensus) continue;
    fieldOut.consensus_items += 1;
    fieldOut.label_counts[consensus.value] = (fieldOut.label_counts[consensus.value] || 0) + 1;
  }
  return [...byField.values()].map((fieldOut) => ({
    ...fieldOut,
    consensus_rate: fieldOut.reviewed_items > 0 ? round(fieldOut.consensus_items / fieldOut.reviewed_items, 4) : null,
    min_coaches: CONSENSUS_MIN_COACHES,
    min_agreement: CONSENSUS_MIN_AGREEMENT,
  }));
}

function consensusValue(values) {
  if (values.length < CONSENSUS_MIN_COACHES) return null;
  const counts = new Map();
  for (const value of values) counts.set(value, (counts.get(value) || 0) + 1);
  const sorted = [...counts.entries()].sort((left, right) => right[1] - left[1]);
  if (sorted.length > 1 && sorted[0][1] === sorted[1][1]) return null;
  const agreement = sorted[0][1] / values.length;
  if (agreement < CONSENSUS_MIN_AGREEMENT) return null;
  return { value: sorted[0][0], agreement, n: values.length };
}

async function dashboardStats(env, coachId) {
  const totalTasks = await env.DB.prepare(
    "SELECT COUNT(*) AS n FROM label_tasks WHERE active = 1"
  ).first();
  const myCompleted = await env.DB.prepare(
    `SELECT COUNT(*) AS n
     FROM (
       SELECT session_pitch
       FROM labels
       WHERE coach_id = ?
       GROUP BY session_pitch
       HAVING COUNT(DISTINCT item_name) = ?
     )`
  ).bind(coachId, ACTIVE_LABEL_FIELDS.length).first();
  const totalLabels = await env.DB.prepare("SELECT COUNT(*) AS n FROM labels").first();
  const coachCount = await env.DB.prepare("SELECT COUNT(*) AS n FROM coaches").first();
  return {
    total_tasks: Number(totalTasks.n),
    my_completed_tasks: Number(myCompleted.n),
    my_pending_tasks: Number(totalTasks.n) - Number(myCompleted.n),
    total_labels: Number(totalLabels.n),
    coach_count: Number(coachCount.n),
  };
}

function orderedFieldValues(field, values) {
  const preferred = FIELD_VALUE_ORDER[field] || [];
  const seen = new Set(values);
  const ordered = preferred.filter((value) => seen.has(value));
  for (const value of values.sort()) {
    if (!ordered.includes(value)) ordered.push(value);
  }
  return ordered;
}

function mean(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function sd(values) {
  const avg = mean(values);
  const variance = values.reduce((sum, value) => sum + ((value - avg) ** 2), 0) / (values.length - 1);
  return Math.sqrt(variance);
}

function round(value, digits) {
  return Math.round(value * (10 ** digits)) / (10 ** digits);
}

function pairwiseWelch(groups) {
  const tests = [];
  for (let i = 0; i < groups.length; i += 1) {
    for (let j = i + 1; j < groups.length; j += 1) {
      tests.push(welchSummary(groups[i], groups[j]));
    }
  }
  return tests;
}

function welchSummary(leftGroup, rightGroup) {
  const left = leftGroup.values;
  const right = rightGroup.values;
  if (left.length < 2 || right.length < 2) {
    return {
      test: "welch",
      comparison: `${leftGroup.value}-${rightGroup.value}`,
      reason: "need_at_least_two_values_per_group",
    };
  }
  const leftMean = mean(left);
  const rightMean = mean(right);
  const leftVar = variance(left);
  const rightVar = variance(right);
  const seSquared = (leftVar / left.length) + (rightVar / right.length);
  if (seSquared <= 0) {
    return {
      test: "welch",
      comparison: `${leftGroup.value}-${rightGroup.value}`,
      reason: "zero_standard_error",
    };
  }
  const t = (leftMean - rightMean) / Math.sqrt(seSquared);
  const numerator = seSquared ** 2;
  const denominator = ((leftVar / left.length) ** 2 / (left.length - 1)) + ((rightVar / right.length) ** 2 / (right.length - 1));
  const df = numerator / denominator;
  const p = 2 * (1 - studentTCdf(Math.abs(t), df));
  return {
    test: "welch",
    comparison: `${leftGroup.value}-${rightGroup.value}`,
    t: round(t, 4),
    df: round(df, 4),
    p: round(Math.max(0, Math.min(1, p)), 4),
    mean_diff: round(leftMean - rightMean, 4),
    cohen_d: round(cohenD(left, right), 4),
  };
}

function variance(values) {
  const avg = mean(values);
  return values.reduce((sum, value) => sum + ((value - avg) ** 2), 0) / (values.length - 1);
}

function cohenD(left, right) {
  const pooled = (((left.length - 1) * variance(left)) + ((right.length - 1) * variance(right))) / (left.length + right.length - 2);
  return pooled > 0 ? (mean(left) - mean(right)) / Math.sqrt(pooled) : null;
}

function studentTCdf(t, df) {
  if (df <= 0) return NaN;
  const x = df / (df + (t * t));
  const ib = regularizedIncompleteBeta(x, df / 2, 0.5);
  return 1 - (0.5 * ib);
}

function regularizedIncompleteBeta(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + (a * Math.log(x)) + (b * Math.log(1 - x)));
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betaContinuedFraction(x, a, b)) / a;
  }
  return 1 - ((bt * betaContinuedFraction(1 - x, b, a)) / b);
}

function betaContinuedFraction(x, a, b) {
  const maxIterations = 100;
  const epsilon = 3e-7;
  const fpMin = 1e-30;
  let qab = a + b;
  let qap = a + 1;
  let qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x / qap);
  if (Math.abs(d) < fpMin) d = fpMin;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= maxIterations; m += 1) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + (aa * d);
    if (Math.abs(d) < fpMin) d = fpMin;
    c = 1 + (aa / c);
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    h *= d * c;
    aa = -((a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + (aa * d);
    if (Math.abs(d) < fpMin) d = fpMin;
    c = 1 + (aa / c);
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < epsilon) break;
  }
  return h;
}

function logGamma(value) {
  const coefficients = [
    676.5203681218851,
    -1259.1392167224028,
    771.3234287776531,
    -176.6150291621406,
    12.507343278686905,
    -0.13857109526572012,
    9.984369578019572e-6,
    1.5056327351493116e-7,
  ];
  if (value < 0.5) {
    return Math.log(Math.PI) - Math.log(Math.sin(Math.PI * value)) - logGamma(1 - value);
  }
  let x = 0.9999999999998099;
  const z = value - 1;
  for (let i = 0; i < coefficients.length; i += 1) {
    x += coefficients[i] / (z + i + 1);
  }
  const t = z + coefficients.length - 0.5;
  return (0.5 * Math.log(2 * Math.PI)) + ((z + 0.5) * Math.log(t)) - t + Math.log(x);
}

async function readObject(request) {
  const length = Number(request.headers.get("Content-Length") || "0");
  if (length > MAX_JSON_BODY_BYTES) {
    throw httpError(`JSON body must be ${MAX_JSON_BODY_BYTES} bytes or fewer.`, 413);
  }
  let payload;
  try {
    payload = await request.json();
  } catch {
    throw httpError("Invalid JSON body.", 400);
  }
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw httpError("JSON body must be an object.", 400);
  }
  return payload;
}

function validateCoachName(name) {
  if (!name || name.length > MAX_NAME_LENGTH || !/^[A-Za-z0-9_-]+$/.test(name)) {
    throw httpError("name must be 1-64 characters and contain only letters, numbers, underscores, or hyphens.", 400);
  }
}

function validatePasswordInput(password, fieldName) {
  if (password.length < MIN_PASSWORD_LENGTH || password.length > MAX_PASSWORD_LENGTH) {
    throw httpError(`${fieldName} must be ${MIN_PASSWORD_LENGTH}-${MAX_PASSWORD_LENGTH} characters.`, 400);
  }
}

function json(payload, status = 200, setCookie = "") {
  const headers = {
    "Content-Type": "application/json; charset=utf-8",
    ...securityHeaders(),
  };
  if (setCookie) headers["Set-Cookie"] = setCookie;
  return new Response(JSON.stringify(payload), {
    status,
    headers,
  });
}

function httpError(message, status, expose = true) {
  const error = new Error(message);
  error.status = status;
  error.expose = expose;
  return error;
}

function defaultErrorMessage(status) {
  if (status === 401) return "Authentication required.";
  if (status === 404) return "Not found.";
  if (status === 429) return "Too many requests. Please try again later.";
  if (status >= 500) return "Server error.";
  return "Request failed.";
}

function cookieValue(request, name) {
  const cookies = request.headers.get("Cookie") || "";
  for (const cookie of cookies.split(";")) {
    const [rawName, ...rawValue] = cookie.trim().split("=");
    if (rawName === name) return rawValue.join("=");
  }
  return "";
}

function sessionCookie(request, token) {
  const secure = new URL(request.url).protocol === "https:" ? "; Secure" : "";
  return `${SESSION_COOKIE_NAME}=${token}; Max-Age=${Math.floor(SESSION_TTL_MS / 1000)}; Path=/; HttpOnly; SameSite=Strict${secure}`;
}

function securityHeaders() {
  return {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": "frame-ancestors 'none'",
  };
}

function withSecurityHeaders(response) {
  const headers = new Headers(response.headers);
  for (const [name, value] of Object.entries(securityHeaders())) headers.set(name, value);
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

async function verifyPassword(password, storedHash) {
  const [algorithm, iterationsRaw, salt, expectedHex] = String(storedHash).split("$");
  if (algorithm !== "pbkdf2_sha256") throw httpError("Invalid password configuration.", 400);
  const iterations = Number(iterationsRaw);
  if (!Number.isInteger(iterations) || iterations < 1 || iterations > MAX_WORKERS_PBKDF2_ITERATIONS) {
    throw httpError("Invalid password configuration.", 400);
  }
  const keyMaterial = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(password),
    "PBKDF2",
    false,
    ["deriveBits"]
  );
  const bits = await crypto.subtle.deriveBits(
    {
      name: "PBKDF2",
      hash: "SHA-256",
      salt: new TextEncoder().encode(salt),
      iterations,
    },
    keyMaterial,
    256
  );
  return timingSafeEqual(hex(new Uint8Array(bits)), expectedHex);
}

async function hashPassword(password, salt) {
  const keyMaterial = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(password),
    "PBKDF2",
    false,
    ["deriveBits"]
  );
  const bits = await crypto.subtle.deriveBits(
    {
      name: "PBKDF2",
      hash: "SHA-256",
      salt: new TextEncoder().encode(salt),
      iterations: MAX_WORKERS_PBKDF2_ITERATIONS,
    },
    keyMaterial,
    256
  );
  return `pbkdf2_sha256$${MAX_WORKERS_PBKDF2_ITERATIONS}$${salt}$${hex(new Uint8Array(bits))}`;
}

function hex(bytes) {
  return [...bytes].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

function timingSafeEqual(a, b) {
  if (a.length !== b.length) return false;
  let mismatch = 0;
  for (let i = 0; i < a.length; i += 1) mismatch |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return mismatch === 0;
}
