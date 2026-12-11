package net.flen.maskaremote;

import android.app.Activity;
import android.content.Context;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.text.InputType;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String PREFS = "maska_remote";
    private static final String KEY_HOST = "host";
    private static final String DEFAULT_HOST = "";

    private static final int C_BG = Color.parseColor("#0A0A0C");
    private static final int C_PANEL = Color.parseColor("#131316");
    private static final int C_PANEL2 = Color.parseColor("#1B1B1F");
    private static final int C_LINE = Color.parseColor("#2A2A32");
    private static final int C_INK = Color.parseColor("#F4F4F5");
    private static final int C_MUTED = Color.parseColor("#A1A1AA");
    private static final int C_ACCENT = Color.parseColor("#8FE03B");
    private static final int C_ACCENT_INK = Color.parseColor("#0C1600");
    private static final int C_RED = Color.parseColor("#F0445A");

    private final ExecutorService net = Executors.newSingleThreadExecutor();
    private final Handler ui = new Handler(Looper.getMainLooper());

    private EditText hostInput;
    private TextView statusBadge;
    private ImageView previewImg;
    private TextView previewHint;
    private Button captureBtn;
    private Button toggleBtn;
    private Button delayBtn;

    private boolean stopEnabled = false;
    private int framesTaken = 0;
    private int delaySec = 0;
    private Runnable pendingCapture = null;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().setStatusBarColor(C_BG);
        getWindow().setNavigationBarColor(C_BG);

        SharedPreferences sp = getSharedPreferences(PREFS, MODE_PRIVATE);
        String savedHost = sp.getString(KEY_HOST, DEFAULT_HOST);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(C_BG);
        int pad = dp(16);
        root.setPadding(pad, dp(20), pad, pad);

        // Заголовок + статус
        LinearLayout top = new LinearLayout(this);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);

        TextView title = new TextView(this);
        title.setText("Маска · Пульт");
        title.setTextColor(C_INK);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout.LayoutParams titleLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        top.addView(title, titleLp);

        statusBadge = new TextView(this);
        statusBadge.setText("Подключение…");
        statusBadge.setTextColor(C_MUTED);
        statusBadge.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        statusBadge.setTypeface(Typeface.DEFAULT_BOLD);
        statusBadge.setPadding(dp(12), dp(6), dp(12), dp(6));
        statusBadge.setBackground(roundRect(C_PANEL2, C_LINE, dp(99)));
        top.addView(statusBadge);
        root.addView(top);

        // Строка адреса ПК
        LinearLayout hostRow = new LinearLayout(this);
        hostRow.setOrientation(LinearLayout.HORIZONTAL);
        hostRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams hostRowLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        hostRowLp.topMargin = dp(12);

        hostInput = new EditText(this);
        hostInput.setText(savedHost);
        hostInput.setHint("IP:17890 (из окна Маски)");
        hostInput.setHintTextColor(C_MUTED);
        hostInput.setTextColor(C_INK);
        hostInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        hostInput.setSingleLine(true);
        hostInput.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        hostInput.setPadding(dp(12), dp(10), dp(12), dp(10));
        hostInput.setBackground(roundRect(C_PANEL, C_LINE, dp(12)));
        LinearLayout.LayoutParams inputLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        hostRow.addView(hostInput, inputLp);

        Button connectBtn = new Button(this);
        connectBtn.setText("OK");
        connectBtn.setTextColor(C_INK);
        connectBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        connectBtn.setAllCaps(false);
        connectBtn.setBackground(roundRect(C_PANEL2, C_LINE, dp(12)));
        connectBtn.setOnClickListener(v -> {
            saveHost();
            fetchStatus(true);
        });
        LinearLayout.LayoutParams connLp = new LinearLayout.LayoutParams(dp(64), dp(42));
        connLp.leftMargin = dp(8);
        hostRow.addView(connectBtn, connLp);
        root.addView(hostRow, hostRowLp);

        // Превью текущего стоп-кадра
        FrameLayout previewBox = new FrameLayout(this);
        previewBox.setBackground(roundRect(C_PANEL, C_LINE, dp(16)));
        LinearLayout.LayoutParams prevLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(190));
        prevLp.topMargin = dp(12);

        previewImg = new ImageView(this);
        previewImg.setScaleType(ImageView.ScaleType.FIT_CENTER);
        previewBox.addView(previewImg, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        previewHint = new TextView(this);
        previewHint.setText("Здесь появится текущий стоп-кадр\n(можно нажимать кнопки громкости)");
        previewHint.setGravity(Gravity.CENTER);
        previewHint.setTextColor(C_MUTED);
        previewHint.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        previewBox.addView(previewHint, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        root.addView(previewBox, prevLp);

        // Кнопки режима и таймера
        LinearLayout ctrlRow = new LinearLayout(this);
        ctrlRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams ctrlLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        ctrlLp.topMargin = dp(12);

        toggleBtn = new Button(this);
        toggleBtn.setText("Вкл. Стоп-кадр");
        toggleBtn.setTextColor(C_INK);
        toggleBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        toggleBtn.setAllCaps(false);
        toggleBtn.setBackground(roundRect(C_PANEL2, C_LINE, dp(14)));
        toggleBtn.setOnClickListener(v -> {
            buzz(20);
            callPost("/toggle", true);
        });
        LinearLayout.LayoutParams togLp = new LinearLayout.LayoutParams(0, dp(52), 1.4f);
        ctrlRow.addView(toggleBtn, togLp);

        delayBtn = new Button(this);
        delayBtn.setText("Таймер: 0с");
        delayBtn.setTextColor(C_INK);
        delayBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        delayBtn.setAllCaps(false);
        delayBtn.setBackground(roundRect(C_PANEL2, C_LINE, dp(14)));
        delayBtn.setOnClickListener(v -> {
            delaySec = (delaySec + 1) % 4;
            delayBtn.setText("Таймер: " + delaySec + "с");
            buzz(15);
        });
        LinearLayout.LayoutParams delLp = new LinearLayout.LayoutParams(0, dp(52), 1f);
        delLp.leftMargin = dp(10);
        ctrlRow.addView(delayBtn, delLp);
        root.addView(ctrlRow, ctrlLp);

        // Огромная кнопка СНЯТЬ КАДР
        captureBtn = new Button(this);
        captureBtn.setText("СНЯТЬ КАДР");
        captureBtn.setTextColor(C_ACCENT_INK);
        captureBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 28);
        captureBtn.setTypeface(Typeface.DEFAULT_BOLD);
        captureBtn.setAllCaps(true);
        captureBtn.setBackground(roundRect(C_ACCENT, C_ACCENT, dp(24)));
        captureBtn.setOnClickListener(v -> triggerCapture());
        LinearLayout.LayoutParams capLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f);
        capLp.topMargin = dp(14);
        root.addView(captureBtn, capLp);

        setContentView(root);
        fetchStatus(true);
    }

    @Override
    public boolean onKeyDown(int keyCode, KeyEvent event) {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_UP || keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            triggerCapture();
            return true;
        }
        return super.onKeyDown(keyCode, event);
    }

    private void triggerCapture() {
        if (pendingCapture != null) {
            ui.removeCallbacks(pendingCapture);
            pendingCapture = null;
        }
        if (delaySec <= 0) {
            buzz(35);
            callPost("/capture", true);
            return;
        }
        buzz(15);
        final int[] left = {delaySec};
        pendingCapture = new Runnable() {
            @Override
            public void run() {
                if (left[0] > 0) {
                    captureBtn.setText("ЧЕРЕЗ " + left[0] + "…");
                    left[0]--;
                    ui.postDelayed(this, 1000);
                } else {
                    pendingCapture = null;
                    captureBtn.setText("СНЯТЬ КАДР");
                    buzz(45);
                    callPost("/capture", true);
                }
            }
        };
        ui.post(pendingCapture);
    }

    private String baseUrl() {
        String h = hostInput.getText().toString().trim();
        if (h.isEmpty()) h = DEFAULT_HOST;
        if (!h.startsWith("http://") && !h.startsWith("https://")) {
            h = "http://" + h;
        }
        if (h.endsWith("/")) h = h.substring(0, h.length() - 1);
        return h;
    }

    private void saveHost() {
        getSharedPreferences(PREFS, MODE_PRIVATE)
                .edit()
                .putString(KEY_HOST, hostInput.getText().toString().trim())
                .apply();
    }

    private void fetchStatus(boolean loadPreview) {
        callRequest("GET", "/status", loadPreview);
    }

    private void callPost(String path, boolean loadPreview) {
        saveHost();
        callRequest("POST", path, loadPreview);
    }

    private void callRequest(String method, String path, boolean loadPreview) {
        final String urlStr = baseUrl() + path;
        net.execute(() -> {
            try {
                HttpURLConnection c = (HttpURLConnection) new URL(urlStr).openConnection();
                c.setRequestMethod(method);
                c.setConnectTimeout(2500);
                c.setReadTimeout(2500);
                int code = c.getResponseCode();
                if (code != 200) {
                    throw new Exception("HTTP " + code);
                }
                String body = readText(c.getInputStream());
                c.disconnect();
                JSONObject j = new JSONObject(body);
                boolean en = j.optBoolean("enabled", false);
                boolean has = j.optBoolean("has_frame", false);
                int cnt = j.optInt("frames_taken", 0);
                ui.post(() -> updateUiConnected(en, cnt));
                if (loadPreview && has) {
                    // небольшая пауза, чтобы поток камеры успел записать новый кадр
                    if ("/capture".equals(path)) {
                        try { Thread.sleep(120); } catch (InterruptedException ignored) {}
                    }
                    loadFrame();
                }
            } catch (Exception e) {
                ui.post(() -> {
                    statusBadge.setText("Нет связи");
                    statusBadge.setTextColor(C_RED);
                    statusBadge.setBackground(roundRect(C_PANEL2, C_RED, dp(99)));
                });
            }
        });
    }

    private void loadFrame() {
        final String urlStr = baseUrl() + "/frame.jpg?t=" + System.currentTimeMillis();
        try {
            HttpURLConnection c = (HttpURLConnection) new URL(urlStr).openConnection();
            c.setConnectTimeout(2500);
            c.setReadTimeout(2500);
            if (c.getResponseCode() == 200) {
                byte[] bytes = readBytes(c.getInputStream());
                Bitmap bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.length);
                if (bmp != null) {
                    ui.post(() -> {
                        previewImg.setImageBitmap(bmp);
                        previewHint.setVisibility(View.GONE);
                    });
                }
            }
            c.disconnect();
        } catch (Exception ignored) {
        }
    }

    private void updateUiConnected(boolean enabled, int count) {
        stopEnabled = enabled;
        framesTaken = count;
        if (enabled) {
            statusBadge.setText("STOP MOTION · #" + count);
            statusBadge.setTextColor(C_ACCENT_INK);
            statusBadge.setBackground(roundRect(C_ACCENT, C_ACCENT, dp(99)));
            toggleBtn.setText("Вернуть живую камеру");
        } else {
            statusBadge.setText("ЖИВАЯ КАМЕРА");
            statusBadge.setTextColor(C_INK);
            statusBadge.setBackground(roundRect(C_PANEL2, C_LINE, dp(99)));
            toggleBtn.setText("Вкл. Стоп-кадр");
        }
    }

    private void buzz(int ms) {
        try {
            Vibrator v = (Vibrator) getSystemService(Context.VIBRATOR_SERVICE);
            if (v != null && v.hasVibrator()) {
                v.vibrate(VibrationEffect.createOneShot(ms, VibrationEffect.DEFAULT_AMPLITUDE));
            }
        } catch (Exception ignored) {
        }
    }

    private GradientDrawable roundRect(int fill, int stroke, int radiusPx) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(radiusPx);
        d.setStroke(dp(1), stroke);
        return d;
    }

    private int dp(int v) {
        return Math.round(TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics()));
    }

    private static String readText(InputStream in) throws Exception {
        return new String(readBytes(in), "UTF-8");
    }

    private static byte[] readBytes(InputStream in) throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[4096];
        int n;
        while ((n = in.read(buf)) >= 0) {
            out.write(buf, 0, n);
        }
        return out.toByteArray();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        net.shutdownNow();
    }
}
