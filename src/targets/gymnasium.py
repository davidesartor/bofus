"""Gymnasium continuous-control tasks as functional objectives, closed or open loop."""

from typing import Callable

import gymnasium as gym
import numpy as np
from jaxtyping import Float

# a candidate function, called on one point at a time
Policy = Callable[[Float[np.ndarray, "d"]], Float[np.ndarray, "k"]]


class VideoRecorder(gym.Wrapper):
    """Pipe every other frame, at a third of the resolution, straight into one H.264 mp4 per episode (VS Code's preview plays no webm)."""

    def __init__(
        self, env: gym.Env, video_dir: str, frame_stride: int = 2, pixel_stride: int = 3
    ):
        super().__init__(env)
        self.video_dir = video_dir
        self.frame_stride, self.pixel_stride = frame_stride, pixel_stride
        self.writer, self.episode, self.step_count = None, 0, 0

    def reset(self, **kwargs):
        self.close_writer()
        out = self.env.reset(**kwargs)
        self.step_count = 0
        self.capture()
        return out

    def step(self, action):
        out = self.env.step(action)
        self.step_count += 1
        if self.step_count % self.frame_stride == 0:
            self.capture()
        return out

    def capture(self):
        frame = np.ascontiguousarray(
            self.env.render()[:: self.pixel_stride, :: self.pixel_stride]
        )
        if self.writer is None:
            import imageio_ffmpeg

            height, width, _ = frame.shape
            self.writer = imageio_ffmpeg.write_frames(
                f"{self.video_dir}/episode_{self.episode}.mp4",
                (width, height),
                fps=self.env.metadata.get("render_fps", 30) / self.frame_stride,
                codec="libx264",
                quality=None,
                pix_fmt_out="yuv420p",
                macro_block_size=2,
                ffmpeg_log_level="error",
                output_params=[
                    "-crf",
                    "30",
                    "-preset",
                    "veryfast",
                    "-movflags",
                    "+faststart",
                    "-an",
                ],
            )
            self.writer.send(None)
        self.writer.send(frame)

    def close_writer(self):
        if self.writer is not None:
            self.writer.close()
            self.writer, self.episode = None, self.episode + 1

    def close(self):
        self.close_writer()
        super().close()


def make_env(env_id: str, horizon: int, video_dir: str | None, **kwargs) -> gym.Env:
    """gym.make with an episode length of horizon steps, wrapped to record every episode to
    video_dir when given."""
    if video_dir is None:
        return gym.make(env_id, max_episode_steps=horizon, **kwargs)
    env = gym.make(env_id, max_episode_steps=horizon, render_mode="rgb_array", **kwargs)

    # gymnasium 1.4 swaps the model's tracking camera for a static free one unless named
    renderer = getattr(env.unwrapped, "mujoco_renderer", None)
    if renderer is not None:
        import mujoco

        track = mujoco.mj_name2id(renderer.model, mujoco.mjtObj.mjOBJ_CAMERA, "track")
        if track != -1:
            renderer.camera_id = track
    return VideoRecorder(env, video_dir)


def normalized_time(step: int, horizon: int) -> Float[np.ndarray, "1"]:
    """Step index mapped linearly onto [-1, 1]."""
    return np.array([2 * step / (horizon - 1) - 1])


def rescale(v: np.ndarray, low: np.ndarray, high: np.ndarray) -> Float[np.ndarray, "d"]:
    """Box [low, high] mapped linearly onto [-1, 1], clipped."""
    return np.clip(2 * (v - low) / (high - low) - 1, -1, 1)


def wrap(theta: float) -> float:
    """Angle wrapped into [-pi, pi]."""
    return np.arctan2(np.sin(theta), np.cos(theta))


def squash(u: Float[np.ndarray, "k"], low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Unbounded u tanh-squashed into the box [low, high]."""
    return low + (np.tanh(np.asarray(u, dtype=np.float64)) + 1) * 0.5 * (high - low)


def ramp(v: float, floor: float, lo: float, hi: float = np.inf, ceil: float = np.inf) -> float:
    """1 on [lo, hi], linear down to 0 at floor and ceil: a healthy range without the cliff."""
    up = (v - floor) / (lo - floor)
    down = 1.0 if np.isinf(ceil) else (ceil - v) / (ceil - hi)
    return float(np.clip(min(up, down), 0.0, 1.0))


class Pendulum:
    """Swing up and balance a pendulum.

    Policy: (angle, angular velocity) -> torque.
    """

    def __init__(
        self,
        n_rollouts: int = 1,  # one start state for now
        open_loop: bool = False,
        video_dir: str | None = None,
    ):
        self.env_id = "Pendulum-v1"
        # episode length in steps: 10 s to swing up and hold; open loop 5 s, the swing-up and a
        # short hold (the m bumps per action span the whole horizon, so it is kept short)
        self.horizon = 100 if open_loop else 200
        self.n_rollouts = n_rollouts
        self.open_loop = open_loop
        self.video_dir = video_dir
        self.d = 1 if open_loop else 2
        self.k = 1
        self.optimum = None
        self.periodic = (False,) if open_loop else (True, False)
        self.low, self.high = np.array(
            [
                (-np.pi, np.pi),  # angle
                (-8, 8),  # angular velocity, clipped by the env
            ]
        ).T

    def __call__(self, f: Policy) -> float:
        env = make_env(self.env_id, self.horizon, self.video_dir)

        returns = []
        for seed in range(self.n_rollouts):
            obs, _ = env.reset(seed=seed)
            total, done, step = 0.0, False, 0
            while not done:
                if self.open_loop:
                    x = normalized_time(step, self.horizon)
                else:
                    cos_theta, sin_theta, theta_dot = obs
                    x = rescale(
                        np.array([np.arctan2(sin_theta, cos_theta), theta_dot]),
                        self.low,
                        self.high,
                    )
                u = f(x)
                action = squash(u, env.action_space.low, env.action_space.high)
                obs, reward, terminated, truncated, _ = env.step(action)
                if not (np.isfinite(reward) and np.isfinite(obs).all()):
                    break
                total += float(reward)
                done = terminated or truncated
                step += 1
            returns.append(total)
        env.close()
        return -float(np.mean(returns)) / self.horizon


class Swimmer:
    """Propel a three-link swimmer forward through viscous fluid.

    Policy: (tip angle, 2 joint angles, vx, vy, tip and 2 joint angular velocities) -> 2
        joint torques.
    """

    def __init__(
        self,
        n_rollouts: int = 1,  # one start state for now
        open_loop: bool = False,
        video_dir: str | None = None,
    ):
        self.env_id = "Swimmer-v5"
        # 12 s for several strokes; open loop 4 s, one or two strokes
        self.horizon = 100 if open_loop else 300
        self.n_rollouts = n_rollouts
        self.open_loop = open_loop
        self.video_dir = video_dir
        self.d = 1 if open_loop else 8
        self.k = 2
        self.optimum = None
        self.periodic = (False,) if open_loop else (True,) + (False,) * 7
        self.low, self.high = np.array(
            [
                (-np.pi, np.pi),  # heading, wrapped
                (-1.75, 1.75),  # joint 1 angle, joint limits
                (-1.75, 1.75),  # joint 2 angle
                (-5, 5),  # vx
                (-5, 5),  # vy
                (-5, 5),  # heading angular velocity
                (-10, 10),  # joint 1 angular velocity
                (-10, 10),  # joint 2 angular velocity
            ]
        ).T

    def __call__(self, f: Policy) -> float:
        env = make_env(self.env_id, self.horizon, self.video_dir)

        returns = []
        for seed in range(self.n_rollouts):
            obs, _ = env.reset(seed=seed)
            total, done, step = 0.0, False, 0
            while not done:
                if self.open_loop:
                    x = normalized_time(step, self.horizon)
                else:
                    x = rescale(np.r_[wrap(obs[0]), obs[1:]], self.low, self.high)
                u = f(x)
                action = squash(u, env.action_space.low, env.action_space.high)
                obs, reward, terminated, truncated, _ = env.step(action)
                if not (np.isfinite(reward) and np.isfinite(obs).all()):
                    break
                total += float(reward)
                done = terminated or truncated
                step += 1
            returns.append(total)
        env.close()
        return -float(np.mean(returns)) / self.horizon


class Ant:
    """Walk a four-legged ant forward.

    Policy: (height, torso quaternion, 8 joint angles, 14 velocities) -> 8 joint torques.
    """

    def __init__(
        self,
        n_rollouts: int = 1,  # one start state for now
        open_loop: bool = False,
        video_dir: str | None = None,
    ):
        self.env_id = "Ant-v5"
        # 10 s; open loop 2.5 s, a few gait periods
        self.horizon = 50 if open_loop else 200
        self.n_rollouts = n_rollouts
        self.open_loop = open_loop
        self.video_dir = video_dir
        self.d = 1 if open_loop else 27
        self.k = 8
        self.optimum = None
        self.periodic = (False,) * self.d
        self.low, self.high = np.array(
            [
                (0.25, 2.0),  # torso height
                *[(-1, 1)] * 4,  # torso quaternion
                (-0.7, 0.7),  # hip 1, joint limits
                (0.35, 1.4),  # ankle 1
                (-0.7, 0.7),  # hip 2, joint limits
                (-1.4, -0.35),  # ankle 2
                (-0.7, 0.7),  # hip 3, joint limits
                (-1.4, -0.35),  # ankle 3
                (-0.7, 0.7),  # hip 4, joint limits
                (0.35, 1.4),  # ankle 4
                (-10, 10),  # vx
                (-10, 10),  # vy
                (-6, 6),  # vz
                *[(-15, 15)] * 3,  # torso angular velocity
                *[(-20, 20)] * 8,  # joint velocities
            ]
        ).T

    def __call__(self, f: Policy) -> float:
        # no contact forces in the observation; full-horizon episodes, since a fall ending the
        # episode would make the return jump with the policy
        env = make_env(
            self.env_id,
            self.horizon,
            self.video_dir,
            include_cfrc_ext_in_observation=False,
            terminate_when_unhealthy=False,
        )

        returns = []
        for seed in range(self.n_rollouts):
            obs, _ = env.reset(seed=seed)
            total, done, step = 0.0, False, 0
            while not done:
                if self.open_loop:
                    x = normalized_time(step, self.horizon)
                else:
                    x = rescale(obs, self.low, self.high)
                u = f(x)
                action = squash(u, env.action_space.low, env.action_space.high)
                obs, reward, terminated, truncated, info = env.step(action)
                if not (np.isfinite(reward) and np.isfinite(obs).all()):
                    break
                # healthy reward ramped from 0.1 into gym's healthy height range, not cut off
                healthy = ramp(obs[0], 0.1, 0.2, 1.0, 1.5)
                total += float(reward - info["reward_survive"] + healthy)
                done = terminated or truncated
                step += 1
            returns.append(total)
        env.close()
        return -float(np.mean(returns)) / self.horizon


ENVS = {
    "Pendulum-v1": Pendulum,
    "Swimmer-v5": Swimmer,
    "Ant-v5": Ant,
}
