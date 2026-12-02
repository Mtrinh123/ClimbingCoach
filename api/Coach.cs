// C# port of coach.py: measurements and coaching rules. Keep the two in step.
namespace ClimbingCoach.Api;

public record Point(double X, double Y);

/// One sampled video frame. Landmarks are MediaPipe's 33 [x, y, visibility] with x and y from 0 to 1; null = no body.
public record FrameIn(double TimeS, double[][]? Landmarks);

public record AnalyzeRequest(int Width, int Height, List<FrameIn> Frames);

public record Tip(double StartS, double EndS, string Name, string Message);

/// ClimbS: time on the wall. StraightArmsPct: share of it on straight arms, null if no elbow was seen.
public record AnalyzeResponse(int FramesChecked, int ClimbingFrames, double ClimbS, int? StraightArmsPct, List<Tip> Tips);

public class Metrics
{
    public int? LeftElbow, RightElbow;
    public bool? FacingCamera;
    public double? LegsVsTorso;
    public Dictionary<string, Point> Pose = new();
}

public record Frame(double TimeS, bool Climbing, Metrics M);

public static class Coach
{
    const int LShoulder = 11, RShoulder = 12, LElbow = 13, RElbow = 14, LWrist = 15, RWrist = 16;
    const int LHip = 23, RHip = 24, LAnkle = 27, RAnkle = 28;
    static readonly Dictionary<string, int> Tracked = new()
    {
        ["l_wrist"] = LWrist, ["r_wrist"] = RWrist, ["l_elbow"] = LElbow, ["r_elbow"] = RElbow,
        ["l_ankle"] = LAnkle, ["r_ankle"] = RAnkle,
    };

    public const double BentArm = 120, Still = 0.15, MinRestS = 1.0, HighReach = 0.4, StraightLegs = 1.2;
    public const double LongPauseS = 3.0, OverheadS = 3.0, HangingLegs = 1.1, FeetUnder = 0.4, FeetTogether = 0.8;
    const double MinVisibility = 0.5;

    public static double Angle(Point a, Point b, Point c)
    {
        double abx = a.X - b.X, aby = a.Y - b.Y, cbx = c.X - b.X, cby = c.Y - b.Y;
        double norm = Math.Sqrt(abx * abx + aby * aby) * Math.Sqrt(cbx * cbx + cby * cby);
        if (norm == 0) return 0;
        return Math.Acos(Math.Clamp((abx * cbx + aby * cby) / norm, -1, 1)) * 180 / Math.PI;
    }

    /// Technique signals for one frame. Points are pixels with y growing downward.
    public static Metrics Measure(Point[] p, bool[] seen)
    {
        var m = new Metrics();
        if (seen[LShoulder] && seen[LElbow] && seen[LWrist]) m.LeftElbow = (int)Math.Round(Angle(p[LShoulder], p[LElbow], p[LWrist]));
        if (seen[RShoulder] && seen[RElbow] && seen[RWrist]) m.RightElbow = (int)Math.Round(Angle(p[RShoulder], p[RElbow], p[RWrist]));
        if (seen[LShoulder] && seen[RShoulder]) m.FacingCamera = p[LShoulder].X > p[RShoulder].X;
        if (!(seen[LShoulder] && seen[RShoulder] && seen[LHip] && seen[RHip])) return m;
        var hip = new Point((p[LHip].X + p[RHip].X) / 2, (p[LHip].Y + p[RHip].Y) / 2);
        double torso = hip.Y - (p[LShoulder].Y + p[RShoulder].Y) / 2;
        if (torso <= 0) return m;
        // Body shape in torso lengths from the hips, so camera distance and panning don't matter
        foreach (var (name, i) in Tracked)
            if (seen[i]) m.Pose[name] = new Point((p[i].X - hip.X) / torso, (p[i].Y - hip.Y) / torso);
        if (seen[LAnkle] && seen[RAnkle]) m.LegsVsTorso = ((p[LAnkle].Y + p[RAnkle].Y) / 2 - hip.Y) / torso;
        return m;
    }

    /// The farthest any tracked point moved between two frames. Max, not average: one hand moving is a move.
    public static double? Movement(Dictionary<string, Point> before, Dictionary<string, Point> after)
    {
        var shared = before.Keys.Intersect(after.Keys).ToList();
        if (shared.Count == 0) return null;
        return shared.Max(k => Math.Sqrt(Math.Pow(before[k].X - after[k].X, 2) + Math.Pow(before[k].Y - after[k].Y, 2)));
    }

    static bool BentArmAt(Metrics m) => Math.Min(m.LeftElbow ?? 180, m.RightElbow ?? 180) < BentArm;

    static bool HandsOverhead(Metrics m) =>
        m.Pose.TryGetValue("l_wrist", out var l) && m.Pose.TryGetValue("r_wrist", out var r) && l.Y < -1 && r.Y < -1;

    static bool FeetOff(Metrics m)
    {
        if (!HandsOverhead(m) || !m.Pose.TryGetValue("l_ankle", out var l) || !m.Pose.TryGetValue("r_ankle", out var r)) return false;
        return (m.LegsVsTorso ?? 0) > HangingLegs && Math.Abs((l.X + r.X) / 2) < FeetUnder && Math.Abs(l.X - r.X) < FeetTogether;
    }

    static bool HighReachFeetLow(Metrics m)
    {
        var hands = new[] { "l_wrist", "r_wrist" }.Where(m.Pose.ContainsKey).Select(k => m.Pose[k].Y).ToList();
        return hands.Count > 0 && hands.Min() < -1 - HighReach && (m.LegsVsTorso ?? 0) > StraightLegs;
    }

    // No comparing across a gap off the wall
    static bool IsStill(Frame f, Frame? prev) => prev is { Climbing: true } && Movement(prev.M.Pose, f.M.Pose) is double d && d < Still;

    /// Groups consecutive climbing frames that pass the test into (first index, last index) pairs. Off-wall frames split a run.
    static List<(int First, int Last)> Runs(List<Frame> frames, Func<Frame, Frame?, bool> test)
    {
        var groups = new List<(int, int)>();
        int start = -1;
        for (int i = 0; i <= frames.Count; i++)
        {
            bool pass = i < frames.Count && frames[i].Climbing && test(frames[i], i > 0 ? frames[i - 1] : null);
            if (pass && start < 0) start = i;
            if (!pass && start >= 0) { groups.Add((start, i - 1)); start = -1; }
        }
        return groups;
    }

    public static List<Tip> FindTips(List<Frame> frames)
    {
        var c = frames;
        var tips = new List<Tip>();

        IEnumerable<(double, double)> StillSpans(Func<Metrics, bool> test, double minS)
        {
            foreach (var (first, last) in Runs(c, (f, prev) => IsStill(f, prev) && test(f.M)))
            {
                double start = c[first - 1].TimeS; // the still stretch began one frame before its first still step
                if (c[last].TimeS - start >= minS) yield return (start, c[last].TimeS);
            }
        }

        var rests = StillSpans(BentArmAt, MinRestS).ToList();
        foreach (var (s, e) in rests)
            tips.Add(new(s, e, "rest_on_bent_arms", "You're holding still with bent arms. Straighten them to rest on your skeleton, not your muscles."));
        foreach (var (s, e) in StillSpans(_ => true, LongPauseS))
            if (!rests.Any(r => r.Item1 <= e && s <= r.Item2)) // the bent-arm tip already covers this stop
                tips.Add(new(s, e, "long_pause", "Long pause on the wall. Plan the sequence from the ground so you can climb through without stopping."));
        foreach (var (f, l) in Runs(c, (f, _) => HandsOverhead(f.M)))
            if (c[l].TimeS - c[f].TimeS >= OverheadS)
                tips.Add(new(c[f].TimeS, c[l].TimeS, "hands_overhead", "Both hands above your head for a while. Drop one arm and shake it out when you can."));
        foreach (var (f, l) in Runs(c, (f, _) => FeetOff(f.M)))
            tips.Add(new(c[f].TimeS, c[l].TimeS, "feet_off", "Your feet came off the wall. Keep weight on your feet to save your arms."));
        foreach (var (f, l) in Runs(c, (f, _) => HighReachFeetLow(f.M) && !FeetOff(f.M)))
            tips.Add(new(c[f].TimeS, c[l].TimeS, "feet_low_on_reach", "Big reach with straight legs. Step your feet up first so the hold comes to you."));

        return tips.OrderBy(t => t.StartS).ToList();
    }

    /// Turns raw MediaPipe landmarks into measured frames, then tips.
    public static AnalyzeResponse Analyze(AnalyzeRequest req)
    {
        var frames = req.Frames.OrderBy(f => f.TimeS).Select(f =>
        {
            if (f.Landmarks is not { Length: 33 } lms) return new Frame(f.TimeS, false, new Metrics());
            var points = lms.Select(l => new Point(l[0] * req.Width, l[1] * req.Height)).ToArray();
            var seen = lms.Select(l => l.Length > 2 && l[2] >= MinVisibility).ToArray();
            var m = Measure(points, seen);
            // Filmed from behind: facing the camera (or shoulders not seen) means off the wall
            return new Frame(f.TimeS, m.FacingCamera == false, m);
        }).ToList();
        var on = frames.Where(f => f.Climbing).ToList();
        var arms = on.Where(f => f.M.LeftElbow != null || f.M.RightElbow != null).ToList();
        double climbS = on.Count > 0 ? Math.Round(on[^1].TimeS - on[0].TimeS, 1) : 0;
        int? straightPct = arms.Count > 0
            ? (int)Math.Round(100.0 * arms.Count(f => !BentArmAt(f.M)) / arms.Count, MidpointRounding.ToEven)
            : null;
        return new(frames.Count, on.Count, climbS, straightPct, FindTips(frames));
    }
}
