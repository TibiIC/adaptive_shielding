import java.lang.reflect.Field;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.*;

import tau.smlab.syntech.controller.StaticController;
import tau.smlab.syntech.controller.executor.ControllerExecutor;

/** Pure-Java replay of a recorded executor run (no JPype): java ExecutorStress <controller dir> <ref.txt> <reps> <bg GC period ms, 0 = off> */
public class ExecutorStress {

    static Map<String, String> kv(String s) {
        Map<String, String> m = new HashMap<>();
        for (String p : s.split(";")) {
            String[] a = p.split("=", 2);
            m.put(a[0], a[1]);
        }
        return m;
    }

    static List<String> canon(List<Map<String, String>> legal) {
        List<String> out = new ArrayList<>();
        for (Map<String, String> m : legal) {
            StringBuilder b = new StringBuilder();
            for (String k : new TreeSet<>(m.keySet())) b.append(b.length() > 0 ? "," : "").append(k).append("=").append(m.get(k));
            out.add(b.toString());
        }
        Collections.sort(out);
        return out;
    }

    public static void main(String[] args) throws Exception {
        List<String> lines = Files.readAllLines(Paths.get(args[1]));
        int reps = Integer.parseInt(args[2]);
        long bg = Long.parseLong(args[3]);
        Map<String, String> init = kv(lines.get(0));
        List<Map<String, String>> ins = new ArrayList<>(), outs = new ArrayList<>();
        List<List<String>> legal = new ArrayList<>();
        for (String l : lines.subList(1, lines.size())) {
            String[] p = l.split("\\|");
            ins.add(kv(p[0]));
            outs.add(kv(p[1]));
            List<String> e = new ArrayList<>(Arrays.asList(p[2].split("#")));
            Collections.sort(e);
            legal.add(e);
        }
        System.setOut(new java.io.PrintStream(java.io.OutputStream.nullOutputStream()));
        java.io.PrintStream log = System.err;

        ControllerExecutor ex = new ControllerExecutor(new StaticController(), args[0]);
        Field cur = ControllerExecutor.class.getDeclaredField("currentState");
        cur.setAccessible(true);
        if (bg > 0) {
            Thread t = new Thread(() -> {
                while (true) {
                    System.gc();
                    try { Thread.sleep(bg); } catch (InterruptedException e) { return; }
                }
            });
            t.setDaemon(true);
            t.start();
        }
        int faulty = 0;
        for (int r = 0; r < reps; r++) {
            cur.set(ex, null);
            int mism = 0, first = -1;
            String err = null, diff = null;
            try {
                ex.initState(init);
                for (int i = 0; i < ins.size(); i++) {
                    List<String> got = canon(ex.getAllLegalSystemOutputs(ins.get(i)));
                    if (!got.equals(legal.get(i))) {
                        mism++;
                        if (first < 0) { first = i; diff = "expected=" + legal.get(i) + " got=" + got; }
                    }
                    ex.updateState(ins.get(i), outs.get(i));
                }
            } catch (Throwable e) {
                err = e.toString();
            }
            if (mism > 0 || err != null) {
                faulty++;
                log.println("{\"rep\": " + r + ", \"mismatch_steps\": " + mism + ", \"first_mismatch\": " + first
                        + ", \"diff\": \"" + diff + "\", \"error\": \"" + err + "\"}");
            }
            if (err != null) { reps = r + 1; break; }
        }
        log.println("SUMMARY reps_run=" + reps + " faulty_reps=" + faulty + " bg_ms=" + bg
                + " finalization=" + (Runtime.version().feature() >= 18 ? System.getProperty("jdk.finalization", "default") : "n/a"));
    }
}
