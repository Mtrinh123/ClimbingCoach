using System.Text.Json;
using ClimbingCoach.Api;

public class CoachTests
{
    [Fact]
    public void SampleClimbGivesSameTipsAsPython()
    {
        // Same fixture and expected tips as test_coach.py, so the two versions can't drift apart
        var req = JsonSerializer.Deserialize<AnalyzeRequest>(File.ReadAllText("sample_climb.json"), JsonSerializerOptions.Web)!;
        var res = Coach.Analyze(req);
        Assert.Equal((28.0, 36), (res.ClimbS, res.StraightArmsPct));
        var tips = res.Tips.Select(t => (t.Name, t.StartS, t.EndS));
        Assert.Equal(
        [
            ("hands_overhead", 8.5, 14.5), ("feet_off", 11.5, 11.5),
            ("rest_on_bent_arms", 16.0, 17.0), ("feet_low_on_reach", 24.0, 24.0),
        ], tips);
    }
}
