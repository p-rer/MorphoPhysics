
interface Env {
    GITHUB_TOKEN: string;
}

interface DispatchResult {
    workflow: string;
    status: number | null;
    success: boolean;
    responseBody: string;
    rateLimitRemaining: string | null;
    rateLimitReset: string | null;
    error?: string;
}

const owner = "p-rer";
const repo = "MorphoPhysics";
const apiVersion = "2022-11-28";

const workflows = [
    "python-nightly.yml",
    "cpp-nightly.yml",
    "banded-ldlt-study.yml",
    "rod-phase-solver-study.yml",
    "spatial-anisotropy-study.yml",
] as const;

export default {
    async scheduled(
        controller: ScheduledController,
        env: Env,
        ctx: ExecutionContext,
    ): Promise<void> {
        ctx.waitUntil(dispatchAll(controller, env));
    },
};

async function dispatchAll(
    controller: ScheduledController,
    env: Env,
): Promise<void> {
    const results: DispatchResult[] = [];

    for (const workflow of workflows) {
        const url =
            `https://api.github.com/repos/${owner}/${repo}` +
            `/actions/workflows/${workflow}/dispatches`;

        try {
            const response = await fetch(url, {
                method: "POST",
                headers: {
                    Accept: "application/vnd.github+json",
                    Authorization: `Bearer ${env.GITHUB_TOKEN}`,
                    "X-GitHub-Api-Version": apiVersion,
                    "Content-Type": "application/json",
                    "User-Agent": "morphophysics-nightly-dispatch",
                },
                body: JSON.stringify({ ref: "main" }),
            });

            const responseBody = await response.text();
            const success = response.status === 204;

            results.push({
                workflow,
                status: response.status,
                success,
                responseBody,
                rateLimitRemaining: response.headers.get(
                    "x-ratelimit-remaining",
                ),
                rateLimitReset: response.headers.get(
                    "x-ratelimit-reset",
                ),
            });
        } catch (error) {
            results.push({
                workflow,
                status: null,
                success: false,
                responseBody: "",
                rateLimitRemaining: null,
                rateLimitReset: null,
                error: error instanceof Error ? error.message : String(error),
            });
        }
    }

    const summary = {
        scheduledTime: new Date(controller.scheduledTime).toISOString(),
        cron: controller.cron,
        total: results.length,
        succeeded: results.filter((result) => result.success).length,
        failed: results.filter((result) => !result.success).length,
        results,
    };

    console.log("Workflow dispatch summary:", JSON.stringify(summary));

    const failed = results.filter((result) => !result.success);

    if (failed.length > 0) {
        console.error(
            "Some workflow dispatches failed:",
            JSON.stringify(failed),
        );
    }
}
