model SampledDrive
  "Sample shaft speed every 10 ms and update a controller every 30 ms"
  input Real request(start=10);
  output Real speed(start=0, fixed=true);
  output Real measured;
  output Real torque;
  Clock fast;
  Real demand;
  Real requested;
  Real sampled;
  Real slow;
  Real cmd(start=0);
equation
  fast = Clock(1,100);
  demand = sample(request,fast);
  requested = subSample(demand,3);
  sampled = sample(speed, fast);
  slow = subSample(sampled,3);
  cmd = 0.4*previous(cmd) + 2.0*(requested-slow);
  torque = hold(cmd);
  measured = hold(sampled);
  der(speed) = torque - 0.5*speed;
end SampledDrive;
